import re
import logging, typing, json, sys, time, traceback, datetime
from typing import Any, Dict, Optional, Set, List
from datetime import timezone

try:
    from langfuse import Langfuse

    LANGFUSE_LOADED = True
except ImportError:
    LANGFUSE_LOADED = False
    logging.error("FATAL: Langfuse SDK required.")
    raise ImportError("Langfuse SDK required.")
try:
    from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
except ImportError:

    class BaseMessage:
        pass

    class HumanMessage:
        def __init__(self, c, name=None):
            self.content = c
            self.name = name

    class AIMessage:
        def __init__(self, c):
            self.content = c

    logging.warning("Using fallback BaseMessage/AIMessage.")

logger = logging.getLogger(__name__)


def parse_final_message_content(
    message: typing.Union[Dict, str, BaseMessage, List],
) -> Optional[str]:
    if message is None:
        return None
    if isinstance(message, list):
        return parse_final_message_content(message[-1]) if message else None
    if isinstance(message, dict):
        if "output" in message and isinstance(message["output"], str):
            return message["output"]
        if "messages" in message:
            return parse_final_message_content(message["messages"])
        if "content" in message and isinstance(message["content"], str):
            return message["content"]
        if message.get("type") == "ai" and isinstance(message.get("content"), str):
            return message["content"]
        return None
    if hasattr(message, "content") and isinstance(message.content, str):
        return message.content
    if isinstance(message, str):
        return message
    return None


def process_langfuse_trace(
    trace_id: str,
    relevant_node_names: Set[str],
    final_state: Optional[Dict] = None,
    execution_error: Optional[Exception] = None,
    config_hints: Optional[Dict[str, Any]] = None,
    langfuse_client: Optional[Langfuse] = None,
) -> Dict[str, Any]:
    output = {
        "success": False,
        "trace_id": trace_id,
        "error_message": "Processing did not run",
        "activation_sequence": [],
        "agent_activations": [],
        "error_occurred_during_invoke": execution_error is not None,
        "original_final_state": final_state,
        "original_execution_error": str(execution_error) if execution_error else None,
        "langfuse_trace_id": trace_id,
        "final_result": None,
    }
    time.sleep(1)
    config_hints = config_hints or {}

    if not LANGFUSE_LOADED:
        output["error_message"] = "Langfuse SDK not installed."
        return output
    if not trace_id:
        output["error_message"] = "No Trace ID provided."
        return output

    client_instance = langfuse_client or Langfuse()
    print(f"\n=== [COMMAND PROCESSOR] Processing Langfuse Trace ID: {trace_id} ===")

    try:
        logger.info(f"Fetching trace data for trace ID: {trace_id}")
        retrieved_trace = client_instance.get_trace(trace_id)
        logger.info(f"Successfully retrieved trace: {retrieved_trace.id}")

        print(
            "\n--- [COMMAND PROCESSOR] Extracting Ordered Activations and Outputs ---"
        )
        ordered_activations, activation_sequence_names, processed_ids = [], [], set()

        all_events = []
        if hasattr(retrieved_trace, "observations") and retrieved_trace.observations:
            all_events.extend(o for o in retrieved_trace.observations if o.start_time)
        if hasattr(retrieved_trace, "spans") and retrieved_trace.spans:
            all_events.extend(s for s in retrieved_trace.spans if s.start_time)
        all_events.sort(
            key=lambda x: x.start_time
            or datetime.datetime.min.replace(tzinfo=timezone.utc)
        )

        for event in all_events:
            agent_name = getattr(event, "name", None)
            if agent_name in relevant_node_names and event.id not in processed_ids:
                if (
                    not activation_sequence_names
                    or activation_sequence_names[-1] != agent_name
                ):
                    activation_sequence_names.append(agent_name)

                final_payload = None
                raw_output = getattr(event, "output", None)

                # --- THE FINAL, SIMPLIFIED LOGIC ---
                # The Langfuse callback already unpacks the Command object.
                # The 'output' field in the trace is the state update dictionary itself.
                if isinstance(raw_output, dict):
                    if "update" in raw_output and isinstance(
                        raw_output.get("update"), dict
                    ):
                        # This is the correct payload we need.
                        final_payload = raw_output["update"]
                        # This log should now be printed.
                        logger.info(
                            f"Event {event.id} ({agent_name}) is Command-like. Extracted 'update' payload."
                        )
                    else:
                        # Fallback for cases where the output is a dict but not a Command.
                        # This shouldn't happen in the hierarchical app, but it's safe to have.
                        final_payload = raw_output
                        logger.warning(
                            f"Event {event.id} ({agent_name}) output is a dict but not a Command structure. Using as is."
                        )
                # --- END ---

                if isinstance(final_payload, dict):
                    ordered_activations.append(
                        {
                            "activation_id": event.id,
                            "agent_name": agent_name,
                            "output_dict": final_payload,
                            "start_time": (
                                event.start_time.isoformat()
                                if event.start_time
                                else None
                            ),
                        }
                    )
                    processed_ids.add(event.id)
                else:
                    logger.debug(
                        f"Event {event.id} ({agent_name}) had no extractable dict payload."
                    )

        output["activation_sequence"] = activation_sequence_names
        output["agent_activations"] = ordered_activations
        output["success"] = True
        output["error_message"] = "Trace processed successfully."

    except Exception as e:
        error_msg = f"Error fetching/processing trace: {type(e).__name__}: {e}"
        logger.error(error_msg, exc_info=True)
        output.update(
            {
                "error_message": error_msg,
                "success": False,
                "final_result": f"Trace Error: {error_msg}",
            }
        )

    # The rest of the function remains unchanged.
    print("\n--- [COMMAND PROCESSOR] Determining Final Result ---")
    final_result_source_object = None
    if output["success"] and not output["error_occurred_during_invoke"]:
        try:
            supervisor_node_names = {
                name
                for name, path in config_hints.get("agent_goto_map", {}).items()
                if path is None
            }
            supervisor_node_names.update(config_hints.get("supervisor_node_names", []))
            agent_activations_list = output.get("agent_activations", [])
            for activation in reversed(agent_activations_list):
                if activation.get("agent_name") not in supervisor_node_names:
                    output_dict = activation.get("output_dict", {})
                    if "messages" in output_dict:
                        final_result_source_object = output_dict["messages"]
                        logger.info(
                            f"Found final message content in non-supervisor node '{activation.get('agent_name')}'."
                        )
                        break

            if final_result_source_object is None:
                logger.info("Using fallback logic: checking final_state.")
                final_result_key_hint = config_hints.get("final_result_key", "messages")
                if final_state and final_result_key_hint in final_state:
                    final_result_source_object = final_state.get(final_result_key_hint)

            output["final_result"] = (
                parse_final_message_content(final_result_source_object)
                if final_result_source_object
                else "No final result content found."
            )

        except Exception as final_result_err:
            logger.error(
                f"Error determining final result: {final_result_err}", exc_info=True
            )
            output.update(
                {
                    "final_result": f"Error determining final result: {final_result_err}",
                    "success": False,
                }
            )

    elif output["error_occurred_during_invoke"]:
        output["final_result"] = f"Execution Error: {str(execution_error)}"
        output["success"] = False

    print(f"  Final Result: {str(output.get('final_result','N/A'))[:200]}...")
    print("\n=== [COMMAND PROCESSOR] Finished Processing Trace ===")
    return output


def display_info(extracted_info):
    print("\n\n=== Extracted Execution Summary ===")
    print(f"Success: {extracted_info.get('success')}")
    error_msg = extracted_info.get("error_message")
    if (
        error_msg
        and "successfully" not in error_msg.lower()
        and "did not run" not in error_msg.lower()
    ):
        print(f"Status/Error: {error_msg}")
    print(
        f"Sequence: {' -> '.join(extracted_info.get('activation_sequence', [])) or 'N/A'}"
    )
    print("Activations:")
    activations = extracted_info.get("agent_activations", [])
    if activations:
        for i, act in enumerate(activations):
            print(
                f"  {i+1}: ID={act.get('activation_id')} Agent={act.get('agent_name')} Keys={list(act.get('output_dict',{}).keys())}"
            )
    else:
        print("  None")
    final_result_display = extracted_info.get("final_result", "N/A")
    if isinstance(final_result_display, dict):
        print(f"Final Result (Raw Dict Keys): {list(final_result_display.keys())}...")
    else:
        print(f"Final Result: {str(final_result_display)[:500]}...")
    print("=============================================")
