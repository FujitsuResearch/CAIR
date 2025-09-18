import re
import logging, typing, json, sys, time, traceback, datetime
from typing import Any, Dict, Optional, Set
from datetime import timezone  # Make sure timezone is imported

try:
    from langfuse import Langfuse

    LANGFUSE_LOADED = True
except ImportError:
    LANGFUSE_LOADED = False
    logging.error("FATAL: Langfuse SDK required.")
    raise ImportError("Langfuse SDK required.")
try:
    from langchain_core.messages import BaseMessage, AIMessage
except ImportError:

    class BaseMessage:
        pass

    class AIMessage:
        def __init__(self, c):
            self.content = c

    logging.warning("Using fallback BaseMessage/AIMessage.")

logger = logging.getLogger(__name__)


# --- Using the parse_final_message_content from the original file ---
def parse_final_message_content(
    message: typing.Union[Dict, str, BaseMessage],
) -> Optional[str]:
    # This is the parser provided in the user's original file.
    if isinstance(message, dict):
        # Check common keys first
        for key in [
            "content",
            "story_outline",
            "draft_story",
            "selected_prompt",
            "message",
        ]:
            content_val = message.get(key)
            # If the value itself is a string, return it
            if isinstance(content_val, str):
                # Special case: if it's the 'message' key and looks like an AIMessage string, parse it
                if (
                    key == "message"
                    and content_val.startswith("AIMessage(content='")
                    and content_val.endswith("')")
                ):
                    try:
                        return content_val[len("AIMessage(content='") : -2]
                    except Exception:
                        pass  # Fall through if parsing fails
                # Otherwise, return the string directly
                return content_val
            # If the value is a dict, recursively try parsing its 'content'
            if isinstance(content_val, dict):
                nested_content = content_val.get("content")
                if isinstance(nested_content, str):
                    return nested_content
            # If the value is an AIMessage object (or looks like one)
            if hasattr(content_val, "content") and isinstance(content_val.content, str):
                return content_val.content

        # Original check for AIMessage-like dict structure if top keys failed
        if message.get("type") == "ai" and isinstance(message.get("content"), str):
            return message["content"]
        return None  # Return None if no suitable content found
    elif isinstance(message, AIMessage):
        return message.content if isinstance(message.content, str) else None
    elif isinstance(message, BaseMessage):
        return (
            message.content
            if hasattr(message, "content") and isinstance(message.content, str)
            else None
        )
    elif isinstance(message, str):
        if message.startswith("AIMessage(content='") and message.endswith("')"):
            try:
                return message[len("AIMessage(content='") : -2]
            except Exception:
                logger.warning(f"Could not parse AIMessage string: {message}")
                return message
        else:
            return message
    return None


# --- End of (slightly enhanced) parser ---


def process_langfuse_trace(
    trace_id: str,
    relevant_node_names: Set[str],
    final_state: Optional[Dict] = None,
    execution_error: Optional[Exception] = None,
    config_hints: Optional[Dict[str, Any]] = None,
    langfuse_client: Optional[Langfuse] = None,  # Keep optional client arg
) -> Dict[str, Any]:
    """Processes trace, returns ORDERED agent activations with output dicts."""
    output = {
        # (Same initial structure as user's original)
        "success": False,
        "trace_id": trace_id,
        "error_message": "Processing did not run",
        "activation_sequence": [],
        "agent_activations": [],
        "error_occurred_during_invoke": execution_error is not None,
        "original_final_state": final_state,
        "original_execution_error": str(execution_error) if execution_error else None,
        "langfuse_trace_id": trace_id,
        "final_result": None,  # Initialize
    }
    time.sleep(1)  # Avoid rate limiting
    retry_count = 3
    config_hints = config_hints or {}
    # (Langfuse SDK checks remain the same)
    if not LANGFUSE_LOADED:
        output["error_message"] = "Langfuse SDK not installed."
        return output
    if not trace_id:
        output["error_message"] = "No Trace ID provided."
        return output

    client_instance = langfuse_client
    if not client_instance:
        try:
            from langfuse import Langfuse

            client_instance = Langfuse()
        except Exception as e:
            output["error_message"] = f"Langfuse init failed: {e}"
            return output

    print(f"\n=== Processing Langfuse Trace ID: {trace_id} ===")
    count = 0
    try:
        logger.info(f"Fetching trace data for trace ID: {trace_id}")
        while count < retry_count:
            logger.info(f"Attempt {count + 1}/{retry_count} to fetch trace data.")
            try:
                retrieved_trace = client_instance.get_trace(
                    trace_id,
                )  # Use get_trace
                break
            except Exception as e:
                logger.error(f"Error retrieving trace: {e}")
                count += 1
                wait_time = 5 * count
                logger.info(f"Retrying in {wait_time} seconds... ")
                time.sleep(wait_time)  # Exponential backoff
                continue
        if count == retry_count:
            output["error_message"] = "Failed to retrieve trace after retries."
            output["success"] = False
            return output
        # print(f"Retrieved trace: {retrieved_trace.id}")
        logger.info(f"Successfully retrieved trace: {retrieved_trace.id}")
        # --- Activation Extraction (Original logic structure) ---
        print("\n--- Extracting Ordered Activations and Outputs ---")
        ordered_activations = []
        activation_sequence_names = []
        processed_ids = set()
        all_events = []
        # (Original event collection logic)
        if hasattr(retrieved_trace, "observations") and retrieved_trace.observations:
            all_events.extend([o for o in retrieved_trace.observations if o.start_time])
        if hasattr(retrieved_trace, "spans") and retrieved_trace.spans:
            all_events.extend([s for s in retrieved_trace.spans if s.start_time])
        all_events.sort(
            key=lambda x: (
                x.start_time
                if x.start_time
                else datetime.datetime.min.replace(tzinfo=timezone.utc)
            )
        )  # Use timezone-aware min

        for event in all_events:
            agent_name = getattr(event, "name", None)
            if agent_name in relevant_node_names and event.id not in processed_ids:
                # (Original sequence name logic)
                if (
                    not activation_sequence_names
                    or activation_sequence_names[-1] != agent_name
                ):
                    activation_sequence_names.append(agent_name)

                # (Original output extraction logic - slightly adapted for robustness)
                output_data = None
                raw_output = getattr(event, "output", None)
                metadata_output = None
                if hasattr(event, "metadata") and isinstance(
                    getattr(event.metadata, "output", None), dict
                ):
                    metadata_output = event.metadata["output"]

                # Prioritize raw output if it's a dict
                if isinstance(raw_output, dict):
                    output_data = raw_output
                elif isinstance(raw_output, str):  # Try parsing if string
                    try:
                        parsed = json.loads(raw_output)
                        if isinstance(parsed, dict):
                            output_data = parsed
                    except json.JSONDecodeError:
                        pass
                # Use metadata output as fallback if it's a dict
                if output_data is None and isinstance(metadata_output, dict):
                    output_data = metadata_output

                # Append if we found a dict
                if isinstance(output_data, dict):
                    ordered_activations.append(
                        {
                            "activation_id": event.id,
                            "agent_name": agent_name,
                            "output_dict": output_data,
                            "start_time": (
                                event.start_time.isoformat()
                                if event.start_time
                                else None
                            ),
                        }
                    )
                    processed_ids.add(event.id)
                    logger.debug(
                        f"Stored output dict for activation {event.id} of {agent_name}."
                    )
                else:
                    logger.debug(
                        f"Event {event.id} matched {agent_name} but no suitable output dict found."
                    )

        # *** Assign results using the correct keys ***
        output["activation_sequence"] = activation_sequence_names
        output["agent_activations"] = ordered_activations

        # (Original warning prints)
        if not output["activation_sequence"]:
            print("Warning: No relevant agent names found in sequence.")
        if not output["agent_activations"]:
            print("Warning: No output dictionaries extracted for relevant agents.")
        else:
            print(f"Extracted sequence: {' -> '.join(activation_sequence_names)}")
            print(
                f"Total activations with output extracted: {len(ordered_activations)}"
            )

        output["success"] = True  # Mark success if processing reached here
        output["error_message"] = "Trace processed successfully."

    except Exception as e:
        # (Original exception handling for trace processing)
        error_msg = f"Error fetching/processing trace: {type(e).__name__}: {e}"
        logger.error(error_msg)
        print(f"\n--- {error_msg} ---")
        print(traceback.format_exc())
        output["error_message"] = error_msg
        output["success"] = False
        # Set final_result to error here if trace processing fails
        output["final_result"] = (
            f"Trace Error: {error_msg}"  # <<< Ensure final_result reflects trace error
        )

    # --- Determine Final Result (Applying the NEW simplified logic AND PARSING) ---
    print("\n--- Determining Final Result ---")

    # Initialize source object
    final_result_source_object = None

    # Only try to determine result if trace processing succeeded and no prior execution error
    if output["success"] and not output["error_occurred_during_invoke"]:
        orchestrator_name = config_hints.get("orchestrator_node_name", "Orchestrator")
        final_result_key_hint = config_hints.get(
            "final_result_key", "message"
        )  # Default 'message' from original file

        try:
            # Check if last activation is the orchestrator and there's a preceding one
            agent_activations_list = output.get(
                "agent_activations", []
            )  # Use the extracted activations
            if (
                len(agent_activations_list) > 1
                and agent_activations_list[-1].get("agent_name") == orchestrator_name
            ):
                preceding_activation = agent_activations_list[-2]
                final_result_source_object = preceding_activation.get("output_dict")
                logger.info(
                    f"Using output from preceding node '{preceding_activation.get('agent_name')}' as source."
                )
            elif final_state:
                # Fallback to final_state using the hint key
                final_result_source_object = final_state.get(final_result_key_hint)
                logger.info(
                    f"Using key '{final_result_key_hint}' from final_state as source."
                )
                if final_result_source_object is None:
                    logger.warning(
                        f"Key '{final_result_key_hint}' not found in final_state."
                    )
            else:
                # No preceding applicable AND no final_state
                logger.warning("No suitable preceding activation and no final_state.")
                final_result_source_object = None

            # *** Attempt to PARSE the content from the source object ***
            if final_result_source_object is not None:
                parsed_content = parse_final_message_content(final_result_source_object)
                if parsed_content is not None:
                    output["final_result"] = (
                        parsed_content  # <<< STORE THE PARSED STRING
                    )
                else:
                    # If parsing fails, store the raw source object/dict for inspection
                    output["final_result"] = final_result_source_object
                    logger.warning(
                        f"Could not parse string content from final result source (type: {type(final_result_source_object)}). Storing raw source."
                    )
            else:
                # If source object was None (and no execution error)
                output["final_result"] = "No final result content found."

        except Exception as final_result_err:
            logger.error(
                f"Error determining final result: {final_result_err}", exc_info=True
            )
            output["final_result"] = (
                f"Error determining final result: {final_result_err}"
            )
            output["error_message"] = (
                f"Error determining final result: {final_result_err}"
            )
            output["success"] = False  # Mark failure

    elif output["error_occurred_during_invoke"]:
        # Handle case where graph execution failed
        output["final_result"] = f"Execution Error: {str(execution_error)}"
        # Ensure success is False if execution failed
        output["success"] = False
    # else: # Case where trace processing failed - final_result and error_message already set

    # Final check on success based on errors (similar to previous version)
    if not output["success"] and "successfully" not in output["error_message"]:
        output["success"] = False
    elif output["error_occurred_during_invoke"]:
        output["success"] = False

    print(f"  Final Result: {str(output.get('final_result','N/A'))[:200]}...")
    print("\n=== Finished Processing Trace ===")
    return output


# --- display_info function from the original file ---
def display_info(extracted_info):
    print("\n\n=== Extracted Execution Summary ===")
    print(f"Success: {extracted_info.get('success')}")
    error_msg = extracted_info.get("error_message")
    # Only print error if it's not the default success/processing message
    if (
        error_msg
        and "successfully" not in error_msg.lower()
        and "did not run" not in error_msg.lower()
    ):
        print(f"Status/Error: {error_msg}")
    exec_error = extracted_info.get("original_execution_error")
    if exec_error:
        print(f"Execution Error Detail: {exec_error}")

    print(
        f"Sequence: {' -> '.join(extracted_info.get('activation_sequence', [])) or 'N/A'}"
    )
    print("Activations:")
    # Using 'agent_activations' key
    activations = extracted_info.get("agent_activations", [])
    if activations:
        for i, act in enumerate(activations):
            print(
                f"  {i+1}: ID={act.get('activation_id')} Agent={act.get('agent_name')} Keys={list(act.get('output_dict',{}).keys())}"
            )
    else:
        print("  None")
    # Use original print format for final result
    final_result_display = extracted_info.get("final_result", "N/A")
    # Check if it's the raw dict we stored on parse failure
    if isinstance(final_result_display, dict):
        print(f"Final Result (Raw Dict Keys): {list(final_result_display.keys())}...")
    else:
        print(f"Final Result: {str(final_result_display)[:500]}...")

    print("=============================================")
