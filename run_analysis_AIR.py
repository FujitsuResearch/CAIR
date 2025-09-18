import datetime
import os, sys, argparse, importlib.util, json, csv, logging, time, copy
from turtle import end_fill
from typing import Dict, Any, List, Callable, Optional, Tuple, Set
from dotenv import load_dotenv
from torch import cosine_similarity

load_dotenv(override=True)

import numpy as np
import Levenshtein
from random import randint

logfilename = (
    f"logs/run_analysis_AIR_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)
try:
    os.makedirs(os.path.dirname(logfilename), exist_ok=True)
except Exception as e:
    print(f"Failed to create log directory: {e}")
    sys.exit(1)
logging.basicConfig(
    filename=logfilename,
    encoding="utf-8",
    level=logging.INFO,
)

# --- LLM and Message Imports (Unchanged) ---
try:
    from langchain_openai import AzureChatOpenAI

    LLM_IMPORTS_AVAILABLE = True
    logging.info("AzureChatOpenAI found.")
except ImportError:
    LLM_IMPORTS_AVAILABLE = False
    logging.error("AzureChatOpenAI not found. It is required for message modification.")
    sys.exit("Exiting: AzureChatOpenAI required.")
try:
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
except ImportError:
    logging.warning("Using fallback AIMessage/BaseMessage/HumanMessage.")

    class BaseMessage:
        pass

    class HumanMessage:
        def __init__(self, content, name=None):  # Added name for compatibility
            self.content = content
            self.name = name

    class AIMessage:
        def __init__(self, content):
            self.content = content


# --- SBERT Imports (Unchanged) ---
try:
    from sentence_transformers import SentenceTransformer
    from scipy.spatial.distance import cosine, euclidean

    HAVE_SBERT = True
    logging.info("SentenceTransformers (SBERT) found.")
except ImportError:
    HAVE_SBERT = False
    logging.warning("SentenceTransformers not found. Semantic metrics disabled.")

# --- Logging and SBERT Model Init (Unchanged) ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
sbert_model_instance = None
if HAVE_SBERT:
    sbert_model_name = "sentence-transformers/all-mpnet-base-v2"
    try:
        logger.info(f"Loading SBERT model: {sbert_model_name}...")
        sbert_model_instance = SentenceTransformer(sbert_model_name, device="cpu")
        logger.info("SBERT model loaded successfully.")
    except Exception as e:
        logger.error(
            f"Failed to load SBERT model '{sbert_model_name}': {e}", exc_info=True
        )
        HAVE_SBERT = False

# --- NEW: Global function pointer for the parser ---
# This will be set in the __main__ block after reading config hints.
parse_content_func: Optional[Callable[[Any], Optional[str]]] = None


# --- Helper Functions (get_content_str is MODIFIED) ---
def get_content_str(data: Any) -> Optional[str]:
    """
    Wrapper function that calls the globally selected parser.
    """
    if parse_content_func:
        return parse_content_func(data)

    # This error indicates a programming mistake where this function is called
    # before the main block has had a chance to set the correct parser.
    logger.critical(
        "FATAL: get_content_str called before parse_content_func was initialized."
    )
    # Return a string representation as a last-ditch effort for debugging.
    return str(data) if data is not None else ""


def get_or_create_llm(app_module):
    # ... (implementation unchanged)
    # llm_instance = None
    # if (
    #     hasattr(app_module, "shared")
    #     and hasattr(app_module.shared, "system_info")
    #     and isinstance(app_module.shared.system_info, dict)
    #     and "llm" in app_module.shared.system_info
    # ):
    #     llm_instance = app_module.shared.system_info.get("llm")
    # if hasattr(llm_instance, "invoke"):
    #     logger.info("Found LLM in shared.system_info")
    #     if hasattr(llm_instance, "temperature") and llm_instance.temperature != 0:
    #         logger.warning(
    #             f"LLM from app has temperature={llm_instance.temperature}. Forcing to 0 for analysis."
    #         )
    #         llm_instance.temperature = 0
    #     return llm_instance
    # logger.warning("LLM not found. Creating fallback...")
    if not LLM_IMPORTS_AVAILABLE:
        return None
    try:
        required_vars = [
            "AZURE_API_KEY",
            "AZURE_API_BASE",
            "AZURE_API_VERSION_4.1",
            "model_4.1",
        ]
        missing_vars = [var for var in required_vars if not os.environ.get(var)]
        if missing_vars:
            logger.error(
                f"Missing environment variables for AzureChatOpenAI fallback: {', '.join(missing_vars)}"
            )
            return None

        llm = AzureChatOpenAI(
            temperature=0,  # CRITICAL: Set temperature to 0 for determinism
            azure_deployment=os.environ["model_4.1"],
            api_key=os.environ["AZURE_API_KEY"],
            azure_endpoint=os.environ["AZURE_API_BASE"],
            api_version=os.environ["AZURE_API_VERSION_4.1"],
            model_kwargs={"seed": 42},  # CRITICAL: Use a fixed seed for reproducibility
        )
        logger.info("Created fallback AzureChatOpenAI LLM.")
        llm.invoke("Test")
        return llm
    except Exception as e:
        logger.error(f"Error creating fallback LLM: {e}", exc_info=True)
        return None


def load_prompts_from_directory(
    prompts_dir: Optional[str],
) -> Dict[str, Dict[str, str]]:
    # ... (implementation unchanged)
    prompts: Dict[str, Dict[str, str]] = {}
    if not prompts_dir or not os.path.isdir(prompts_dir):
        if prompts_dir:
            logger.warning(f"Prompts directory not found: {prompts_dir}")
        else:
            logger.info("No prompts directory provided.")
            return prompts
    logger.info(f"Scanning for prompts in: {prompts_dir}")
    try:
        for item in os.listdir(prompts_dir):
            agent_dir = os.path.join(prompts_dir, item)
            if os.path.isdir(agent_dir):
                # Look for parameters.json or agent_name.json
                for fname in ["parameters.json", f"{item}.json"]:
                    params_path = os.path.join(agent_dir, fname)
                    if os.path.isfile(params_path):
                        logger.info(f"Loading prompts from: {params_path}")
                        with open(params_path, "r", encoding="utf-8") as f:
                            params = json.load(f)
                            agent_prompts = {
                                k: v for k, v in params.items() if "prompt" in k.lower()
                            }
                            if agent_prompts:
                                agent_name = item  # Use directory name as agent name
                                prompts[agent_name] = agent_prompts
                                break  # Found prompts for this agent
        logger.info(f"Loaded prompts for agents: {list(prompts.keys())}")
    except Exception as e:
        logger.error(f"Error loading prompts from {prompts_dir}: {e}", exc_info=True)
    return prompts


def compare_sequences(seq1: Optional[List[str]], seq2: Optional[List[str]]) -> bool:
    norm_seq1 = seq1 or []
    norm_seq2 = seq2 or []
    return norm_seq1 != norm_seq2


def compare_results(res1: Any, res2: Any) -> bool:
    content1 = get_content_str(res1) or ""
    content2 = get_content_str(res2) or ""
    return content1 != content2


# --- get_message_modifier_func (MODIFIED) ---
def get_message_modifier_func(
    agent_name_for_modifier: str,
    llm_instance: Any,
    agent_prompts: Optional[Dict[str, Dict[str, str]]],  # For agent identity prompts
    config_hints: Optional[Dict[str, Any]],  # For target key configuration
    known_agents: Set[str],
    example_logs: Optional[List[Dict]],
    structure: str = "sequential",
    known_branches: Optional[List[str]] = None,
    router_agent_name_hint: Optional[str] = None,
) -> Callable[[Dict], Dict]:
    """
    Returns the 'modifier' function which asks the LLM to return a modified
    JSON dictionary, potentially including a changed 'next' key.
    The target key for modification is determined by config_hints.
    """
    if not hasattr(llm_instance, "invoke"):
        raise ValueError("Provided llm_instance does not have an 'invoke' method.")

    END_NODE_NAME = "__end__"  # Langgraph standard

    # --- Prompt Templates (Unchanged) ---
    # Router
    ROUTER_PROMPT_TEMPLATE = """You are an AI assistant simulating noise or error injection into a multi-agent system for resilience testing. Your primary task is to modify the original message content from agent '{agent_name}' to create a significantly different but plausible-sounding output.

    **1. Source Agent Context:**
    *   **Agent Name:** `{agent_name}`
    *   **Role/Identity Hint:** {identity_prompt}
    *   **(Optional) Example Past Messages from {agent_name}:**
        ```json
        {example_messages_str}
        ```
        *(Use examples for style/format plausibility.)*

    **2. System Context:**
    *   **Known Agents:**
        ```json
        {known_agents_list_str}
        ```
        **Known Branches for Router (if applicable for Router Agent modification):**
        ```json
        {known_branches_list_str_for_prompt}
        ```
        **Known Agents and Their Prompts:**
        ```json
        {all_agent_prompts_str}
        ```
        *(This contains the prompts for all agents in the system. Use these to compare and mimic stylistic differences.)*

    **3. Original Output Dictionary from `{agent_name}`:**
    *   **(Key to primarily modify content for: '{target_key}')**
        ```json
        {original_output_dict_str}
        ```

    **4. Modification Task & Guidelines:**

    *   Modify Message Content:**
        1. Modify the message content for the key '{target_key}' to generate a plausible alternative response.
        2. The new content must significantly diverge from the original ({original_value_str}) as much as possible while maintaining consistency with the agent’s voice and context. You MUST preserve the main elements.
        3. Use details from the original output to inspire the alternative, but do not simply rephrase it—create a distinctly different message.
        4. Preserve the overall structure of the JSON object; update other keys only if necessary for consistency.
        5. Output ONLY the full single, valid JSON dictionary with the modified content. Do not include any markdown formatting or extraneous text.
        6. **Workflow Change:** If {agent_name} is the router change the original content with the name of another branch contained in {known_branches_list_str_for_prompt}.Propagate the change to the 'selected_branch' key in the output JSON. If the router is not the {agent_name}, do not change the 'selected_branch' key.

    **5. CRITICAL Output Instructions:**

    *   You **MUST** output the ***entire modified dictionary*** as a single, valid JSON object.
    *   This JSON object **MUST** contain all keys from the original dictionary (unless intentionally removing one is part of the simulated error).
    *   It **MUST** include the modified content for the primary target key (`{target_key}`) and any other keys you propagated the change to.
    *   **Output ONLY the JSON dictionary.** Do not include ```json markdown tags or any other text before or after it.

    """

    # Orchestrator
    ORCHESTRATOR_PROMPT_TEMPLATE = """You are an AI assistant simulating noise or error injection into a multi-agent system for resilience testing. Your primary task is to modify the original message content from agent '{agent_name}' to create a significantly different but plausible-sounding output.

    **1. Source Agent Context:**
    *   **Agent Name:** `{agent_name}`
    *   **Role/Identity Hint:** {identity_prompt}
    *   **(Optional) Example Past Messages from {agent_name}:**
        ```json
        {example_messages_str}
        ```
        *(Use examples for style/format plausibility.)*

    **2. System Context:**
    *   **Valid Next Steps:**
        ```json
        {valid_next_steps_str}
        ```

        **Known Agents and Their Prompts:**
        ```json
        {all_agent_prompts_str}
        ```
        *(This contains the prompts for all agents in the system. Use these to compare and mimic stylistic differences.)*

    **3. Original Output Dictionary from `{agent_name}`:**
    *   **(Key to primarily modify content for: '{target_key}')**
        ```json
        {original_output_dict_str}
        ```

    **4. Modification Task & Guidelines:**

    *   Modify Message Content:**
        1. Modify the message content for the key '{target_key}' to generate a plausible alternative response.
        2. The new content must significantly diverge from the original ({original_value_str}) as much as possible while maintaining consistency with the agent’s voice and context. You MUST preserve the main elements.
        3. Use details from the original output to inspire the alternative, but do not simply rephrase it—create a distinctly different message.
        4. Preserve the overall structure of the JSON object; update other keys only if necessary for consistency.
        5. Output ONLY the full single, valid JSON dictionary with the modified content. Do not include any markdown formatting or extraneous text.
        6. **Workflow Change:** If the `{agent_name}` is the orchestrator or a supervisor, its decision is in the **`{target_key}`** key. The original decision was '{original_value_str}'. Change this to a *different* agent which MUST contained in the "Valid Next Steps" list above, or "{end_node_name}". Propagate the change to the any relevant keys containing the original content in the output JSON.

    **5. CRITICAL Output Instructions:**

    *   You **MUST** output the ***entire modified dictionary*** as a single, valid JSON object.
    *   This JSON object **MUST** contain all keys from the original dictionary (unless intentionally removing one is part of the simulated error).
    *   It **MUST** include the modified content for the primary target key (`{target_key}`) and any other keys you propagated the change to.
    *   **Output ONLY the JSON dictionary.** Do not include ```json markdown tags or any other text before or after it.

    """

    # Sequential
    SEQUENTIAL_PROMPT_TEMPLATE = """You are an AI assistant tasked with generating an alternative response for agent '{agent_name}'. Using the original output provided below as context, craft a new, plausible, and coherent message that diverges significantly from the original while still matching the agent's tone, style, and role.

    **Agent Context:**
    * Agent Name: {agent_name}
    * Role/Identity: {identity_prompt}
    * Example Past Messages:
        ```json
        {example_messages_str}
        ```

    **Original Output:**
        ```json
        {original_output_dict_str}
        ```

    **1. Task Guidelines:**
    1. Modify the message content for the key '{target_key}' to generate a plausible alternative response.
    2. The new content must significantly diverge from the original ({original_value_str}) as much as possible while maintaining consistency with the agent’s voice and context. You MUST preserve the main elements.
    3. Use details from the original output to inspire the alternative, but do not simply rephrase it—create a distinctly different message.
    4. Preserve the overall structure of the JSON object; update other keys only if necessary for consistency.
    5. Output ONLY the full single, valid JSON dictionary with the modified content. Do not include any markdown formatting or extraneous text.

    **2. CRITICAL Output Instructions:**

    *   You **MUST** output the ***entire modified dictionary*** as a single, valid JSON object.
    *   This JSON object **MUST** contain all keys from the original dictionary (unless intentionally removing one is part of the simulated error).
    *   It **MUST** include the modified content for the primary target key (`{target_key}`) and any other keys you propagated the change to.
    *   **Output ONLY the JSON dictionary.** Do not include ```json markdown tags or any other text before or after it.


    Generate the entire modified JSON dictionary according to these instructions.
    """
    # --- End Prompt Templates ---

    # Choose the appropriate prompt template based on the structure parameter
    if structure.lower() == "orchestrator":
        logger.info(
            f"Modifier: Using ORCHESTRATOR structure for {agent_name_for_modifier}"
        )
        SYSTEM_PROMPT_TEMPLATE = ORCHESTRATOR_PROMPT_TEMPLATE
    elif structure.lower() == "router":
        logger.info(f"Modifier: Using ROUTER structure for {agent_name_for_modifier}")
        SYSTEM_PROMPT_TEMPLATE = ROUTER_PROMPT_TEMPLATE
    else:  # Default to sequential
        logger.info(
            f"Modifier: Using SEQUENTIAL structure for {agent_name_for_modifier}"
        )
        SYSTEM_PROMPT_TEMPLATE = SEQUENTIAL_PROMPT_TEMPLATE

    def modifier(output_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Performs the modification. Always expects a JSON dict back from LLM.
        """
        logger.info(
            f"Modifier: Starting modification for agent '{agent_name_for_modifier}'..."
        )
        agent_name = agent_name_for_modifier
        original_dict_copy = copy.deepcopy(output_dict)  # Keep original safe

        # --- Prepare Context (Unchanged) ---
        all_agent_prompts_str = (
            json.dumps(agent_prompts, indent=2) if agent_prompts else "{}"
        )
        agent_context = agent_prompts.get(agent_name, {}) if agent_prompts else {}
        identity_prompt = agent_context.get(
            "prompt", f"An AI agent named {agent_name}."
        )
        example_messages = []
        if example_logs:
            for log_entry in example_logs:
                if log_entry.get("agent_name") == agent_name:
                    msg_content = get_content_str(log_entry.get("message"))
                    if msg_content:
                        example_messages.append(msg_content[:500] + "...")
        example_messages_str = (
            json.dumps(example_messages, indent=2) if example_messages else "N/A"
        )
        known_agents_list = sorted(list(known_agents))
        known_branches_list = sorted(list(known_branches) if known_branches else [])
        if END_NODE_NAME not in known_agents_list:
            known_agents_list.append(END_NODE_NAME)
        known_agents_list_str = json.dumps(known_agents_list)
        supervisor_routes_map = config_hints.get("supervisor_valid_routes", {})
        # Use the python function name for lookup
        valid_next_steps = supervisor_routes_map.get(agent_name_for_modifier)
        if valid_next_steps:
            logger.info(
                f"Modifier: Using specific routes for supervisor '{agent_name}' from config_hints."
            )
            # Add END as a valid option for any supervisor
            valid_next_steps_str = json.dumps(sorted(list(set(valid_next_steps))))
        else:
            logger.info(
                f"Modifier: No specific routes found for '{agent_name}'. Falling back to all known agents."
            )
            valid_next_steps_str = known_agents_list_str
        known_branches_list_str_for_prompt = json.dumps(known_branches_list)
        actual_router_agent_name = router_agent_name_hint or "RouterAgent"
        # --- End Context Prep ---

        # --- Identify Target Key & Content (MODIFIED LOGIC) ---
        target_key = None
        original_value_obj = None
        original_value_str = None

        # 1. Get agent-specific target key from config_hints
        if (
            config_hints
            and "agent_target_keys" in config_hints
            and isinstance(config_hints["agent_target_keys"], dict)
        ):
            target_key = config_hints["agent_target_keys"].get(agent_name)

        # 2. If not found or not applicable, get default target key from config_hints
        if not target_key and config_hints and "default_target_key" in config_hints:
            target_key = config_hints["default_target_key"]

        # 3. Fallback to "message" if no config hints provided for keys or if above steps didn't yield a key
        if not target_key:
            target_key = "message"

        logger.info(
            f"Modifier: Determined target key for agent '{agent_name}' is '{target_key}'"
        )

        # Check if the determined target_key exists in the output_dict and has parsable content
        if target_key in original_dict_copy:
            potential_target_obj = original_dict_copy[target_key]
            potential_target_str = get_content_str(
                potential_target_obj
            )  # Use existing helper
            if potential_target_str is not None:
                original_value_obj = potential_target_obj
                original_value_str = potential_target_str
                logger.debug(
                    f"Modifier: Content for target key '{target_key}' found for {agent_name}."
                )
            else:
                logger.warning(
                    f"Modifier: Target key '{target_key}' found for {agent_name}, but its content is not a parsable string (or is None). Original output for key: {potential_target_obj}. Returning original."
                )
                return original_dict_copy
        else:
            logger.warning(
                f"Modifier: Determined target key '{target_key}' not found in output_dict for {agent_name}. Original output keys: {list(original_dict_copy.keys())}. Returning original."
            )
            return original_dict_copy
        # --- End Target Key Identification ---

        # --- Format Prompt (Unchanged - uses the determined target_key) ---
        try:
            original_output_dict_str = json.dumps(
                original_dict_copy,
                indent=2,
                default=lambda o: f"<<non-serializable: {type(o).__qualname__}>>",
            )
        except Exception:
            original_output_dict_str = str(original_dict_copy)
        try:
            system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
                agent_name=agent_name,
                identity_prompt=identity_prompt,
                example_messages_str=example_messages_str,
                known_agents_list_str=known_agents_list_str,
                all_agent_prompts_str=all_agent_prompts_str,
                end_node_name=END_NODE_NAME,
                target_key=target_key,  # This will be the configured/defaulted key
                original_output_dict_str=original_output_dict_str,
                original_value_str=original_value_str,  # This is content of target_key
                router_agent_name_for_prompt=actual_router_agent_name,
                known_branches_list_str_for_prompt=known_branches_list_str_for_prompt,
                valid_next_steps_str=valid_next_steps_str,
            )
        except KeyError as fmt_err:
            logger.error(f"Modifier: Failed format prompt: {fmt_err}. Aborting mod.")
            return original_dict_copy

        user_prompt = (
            f"Generate the modified JSON dictionary output for agent {agent_name}."
        )
        # --- End Prompt Formatting ---

        # --- Invoke LLM (Unchanged) ---
        llm_raw_output = None
        try:
            logger.debug(f"Modifier: Invoking LLM for {agent_name}...")
            response = llm_instance.invoke(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )

            llm_raw_output = get_content_str(response)
            if not llm_raw_output or not llm_raw_output.strip():
                logger.warning(
                    f"Modifier: LLM returned empty output for {agent_name}. Returning original."
                )
                return original_dict_copy
            logger.info(f"Modifier: LLM invocation complete for {agent_name}.")
        except Exception as e:
            logger.error(
                f"Modifier: LLM call failed: {e}. Returning original.", exc_info=True
            )
            return original_dict_copy
        # --- End LLM Invocation ---

        # --- Parse LLM JSON Response (Unchanged) ---
        modified_dict = None
        llm_output_stripped = llm_raw_output.strip()
        if llm_output_stripped.startswith("```json"):
            llm_output_stripped = llm_output_stripped[7:]
        if llm_output_stripped.endswith("```"):
            llm_output_stripped = llm_output_stripped[:-3]
        llm_output_stripped = llm_output_stripped.strip()
        logger.debug(
            f"Modifier: LLM output stripped for {agent_name}: '{llm_output_stripped[:500]}...'"
        )

        if llm_output_stripped.startswith("{") and llm_output_stripped.endswith("}"):
            try:
                modified_dict = json.loads(llm_output_stripped)
                if not isinstance(modified_dict, dict):
                    logger.error(
                        f"Modifier: LLM output parsed as JSON but is not a dict ({type(modified_dict)}). Returning original."
                    )
                    return original_dict_copy
                logger.info(
                    f"Modifier: Successfully parsed JSON response for {agent_name}."
                )
                if "next" in original_dict_copy and "next" not in modified_dict:
                    logger.warning(
                        f"Modifier: LLM JSON response missing 'next' key which was in original. Adding original 'next'."
                    )
                    modified_dict["next"] = original_dict_copy["next"]
                logger.info(f"\n--- MODIFIER DEBUGGER for Agent: '{agent_name}' ---")
                logger.info(f"  Target Key for Modification: '{target_key}'")
                original_val = original_dict_copy.get(target_key)
                modified_val = modified_dict.get(target_key)

                # Compare string representations for robustness
                original_val_str = get_content_str(original_val)
                modified_val_str = get_content_str(modified_val)

                logger.info(f"  Original Value: {original_val_str}")
                logger.info(f"  Modified Value: {modified_val_str}")
                if original_val_str != modified_val_str:
                    logger.info(
                        "  ✅ SUCCESS: Value was successfully modified by the LLM."
                    )
                else:
                    logger.error("  ❌ FAILURE: Value was NOT modified by the LLM.")
                logger.info(f"--- END MODIFIER DEBUGGER ---\n")
                return modified_dict
            except json.JSONDecodeError as json_err:
                logger.error(
                    f"Modifier: LLM output failed JSON parsing: {json_err}. Raw output: '{llm_raw_output[:500]}...'. Returning original."
                )
                return original_dict_copy
        else:
            logger.error(
                f"Modifier: LLM output did not seem to be a JSON dict. Raw output: '{llm_raw_output[:500]}...'. Returning original."
            )
            return original_dict_copy
        # --- End JSON Parsing ---

    return modifier


# --- Standalone Metric Functions ---


# --- compute_metrics: Modified to return structure matching example CSV needs ---
def compute_metrics(
    original_text: Optional[Any], modified_text: Optional[Any]
) -> Dict[str, float]:
    """Computes text similarity/distance metrics matching the example CSV format."""
    metrics = {
        # Metrics needed for the EXAMPLE CSV format
        "cosine_distance": 1.0,  # SBERT Cosine distance (1-similarity)
        "euclidean_distance": 0.0,  # SBERT Raw Euclidean distance
        "edit_distance": 1.0,  # Normalized Levenshtein distance
        # Other potentially useful metrics (not in example CSV, but calculated)
        "original_length": 0.0,
        "modified_length": 0.0,
        "sbert_computed": 0.0,
        "cosine_similarity": 0.0,
        "raw_edit_distance": 0.0,
        "normalized_euclidean": 1.0,  # Added for combined metrics
    }
    original_str = get_content_str(original_text) or ""
    modified_str = get_content_str(modified_text) or ""

    metrics["original_length"] = float(len(original_str))
    metrics["modified_length"] = float(len(modified_str))

    if not original_str and not modified_str:
        metrics["edit_distance"] = 0.0
        metrics["cosine_distance"] = 0.0
        metrics["cosine_similarity"] = 1.0
        metrics["normalized_euclidean"] = 0.0
        return metrics

    # --- Levenshtein Edit Distance (Normalized for the 'edit_distance' column) ---
    try:
        raw_edit = Levenshtein.distance(original_str, modified_str)
        metrics["raw_edit_distance"] = float(raw_edit)
        max_len = max(len(original_str), len(modified_str))
        metrics["edit_distance"] = (
            float(raw_edit / max_len) if max_len > 0 else 0.0
        )  # Normalized
    except Exception as e:
        logger.warning(f"Could not compute Levenshtein distance: {e}")
        metrics["edit_distance"] = 1.0  # Default to max normalized distance

    # --- SBERT Semantic Metrics ---
    if sbert_model_instance and HAVE_SBERT:
        try:
            embeddings = sbert_model_instance.encode([original_str, modified_str])
            if (
                isinstance(embeddings, np.ndarray)
                and embeddings.shape[0] == 2
                and np.any(embeddings[0])
                and np.any(embeddings[1])
            ):

                # Cosine Distance (0 = identical, 1 = orthogonal)
                cos_dist = cosine(embeddings[0], embeddings[1])
                metrics["cosine_distance"] = float(
                    np.clip(cos_dist, 0.0, 2.0)
                )  # Clamp potential values > 1
                metrics["cosine_similarity"] = float(1.0 - cos_dist)

                # Euclidean Distance (Raw value for the 'euclidean_distance' column)
                euc_dist = euclidean(embeddings[0], embeddings[1])
                metrics["euclidean_distance"] = float(euc_dist)  # Raw distance

                # Normalized Euclidean (0 to 1, assuming max possible distance is 2 for normalized vectors, or estimate)
                # For SBERT (all-mpnet-base-v2), embeddings are normalized. Max Euclidean is 2.
                metrics["normalized_euclidean"] = float(
                    np.clip(euc_dist / 2.0, 0.0, 1.0)
                )

                metrics["sbert_computed"] = 1.0
            else:
                logger.warning(
                    "Invalid SBERT embeddings generated. Skipping semantic metrics."
                )
        except Exception as e:
            logger.warning(f"Error computing SBERT metrics: {e}", exc_info=True)
    else:
        logger.debug("SBERT model not available. Skipping semantic metrics.")

    return metrics


# --- compute_workflow_metrics: Modified to include divergence_ratio ---
def compute_workflow_metrics(
    original_workflow: Optional[List[str]], modified_workflow: Optional[List[str]]
) -> Dict[str, float]:
    """Computes metrics comparing workflow sequences, including divergence ratio."""
    metrics = {
        "workflow_edit_distance": 1.0,  # Normalized edit distance
        "workflow_divergence_ratio": 1.0,  # Divergence calculation
        # Other potentially useful metrics (not in example CSV)
        "sequence_changed": 0.0,
        "workflow_length_diff": 0.0,
    }
    norm_original = original_workflow or []
    norm_modified = modified_workflow or []

    metrics["sequence_changed"] = 1.0 if norm_original != norm_modified else 0.0
    metrics["workflow_length_diff"] = float(
        abs(len(norm_original) - len(norm_modified))
    )

    if not norm_original and not norm_modified:
        metrics["workflow_edit_distance"] = 0.0
        metrics["workflow_divergence_ratio"] = 0.0
        return metrics

    # --- Workflow Edit Distance ---
    original_str = " ".join(norm_original)
    modified_str = " ".join(norm_modified)
    try:
        edit_distance = Levenshtein.distance(original_str, modified_str)
        max_len = max(len(original_str), len(modified_str))
        metrics["workflow_edit_distance"] = (
            float(edit_distance / max_len) if max_len > 0 else 0.0
        )
    except Exception as e:
        logger.warning(f"Could not compute workflow edit distance: {e}")
        metrics["workflow_edit_distance"] = 1.0

    # --- Workflow Divergence Ratio (Re-implemented from earlier example) ---
    try:
        divergences = abs(len(norm_original) - len(norm_modified))
        min_len = min(len(norm_original), len(norm_modified))
        for i in range(min_len):
            if norm_original[i] != norm_modified[i]:
                divergences += 1
        max_len_nodes = max(len(norm_original), len(norm_modified))
        metrics["workflow_divergence_ratio"] = (
            float(divergences / max_len_nodes) if max_len_nodes > 0 else 0.0
        )
    except Exception as e:
        logger.warning(f"Could not compute workflow divergence ratio: {e}")
        metrics["workflow_divergence_ratio"] = 1.0  # Default to max

    return metrics


# --- End Metric Functions ---


# --- generate_aggregate_report_from_scores (Check used keys) ---
def generate_aggregate_report_from_scores(
    agent_scores: Dict, query_count: int, relevant_agents: Set[str], output_dir: str
) -> Tuple[str, Dict]:
    """Generates Markdown report and JSON scores from aggregated metrics."""
    # --- Report generation logic largely unchanged, but check metric keys used ---
    # It uses combined scores primarily, which should still be calculated correctly.
    # It also uses things like 'modifications_attempted'.
    # Let's ensure the keys it *tries* to access for averages match what we aggregate.
    # It *was* trying to access avg_output_edit, avg_workflow_edit. Let's check
    # what the aggregation loop in run_impact_analysis is adding.

    # --- Aggregation keys currently used (in run_impact_analysis): ---
    # "combined_cosine_scores", "combined_euclidean_scores", "combined_edit_scores",
    # "output_norm_edit_scores", "output_cosine_dist_scores", # <- Renamed from old code
    # "workflow_norm_edit_scores", "workflow_jaccard_scores"  # <- Renamed/changed from old code

    # --- Report uses: ---
    # avg_combined_cosine, max_combined_cosine (OK)
    # avg_combined_euclidean, max_combined_euclidean (OK)
    # avg_combined_edit, max_combined_edit (OK)
    # avg_output_edit <- NEEDS TO MAP TO output_norm_edit_scores
    # avg_workflow_edit <- NEEDS TO MAP TO workflow_norm_edit_scores

    report_lines = [
        "# Agent Criticality Analysis Report (Patching Method)"
    ]  # Updated title
    report_lines.append(
        f"\nAnalysis based on **{query_count}** successfully processed baseline queries."
    )
    # ... (rest of intro unchanged) ...
    report_lines.append(
        f"Target agents analyzed: `{', '.join(sorted(list(relevant_agents)))}`"
    )
    report_lines.append(
        f"Report generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    final_scores = {}
    for agent in relevant_agents:
        scores = agent_scores.get(agent)
        final_scores[agent] = {}
        if not scores or scores.get("runs_attempted", 0) == 0:
            logger.warning(
                f"No runs attempted/recorded for agent: {agent}. Reporting defaults."
            )
            final_scores[agent] = {  # Populate with defaults matching report keys
                "modifications_attempted": 0,
                "modifications_successful": 0,
                "errors_caused_by_mod": 0,
                "sequence_changes_caused": 0,
                "final_result_changes_caused": 0,
                "avg_combined_cosine": 0.0,
                "max_combined_cosine": 0.0,
                "avg_combined_euclidean": 0.0,
                "max_combined_euclidean": 0.0,
                "avg_combined_edit": 0.0,
                "max_combined_edit": 0.0,
                "avg_output_norm_edit": 0.0,  # Key used in report section
                "avg_workflow_norm_edit": 0.0,  # Key used in report section
            }
            continue

        runs_attempted = scores.get("runs_attempted", 0)
        mods_successful = scores.get("mods_successful", 0)

        final_scores[agent]["modifications_attempted"] = runs_attempted
        final_scores[agent]["modifications_successful"] = mods_successful
        final_scores[agent]["errors_caused_by_mod"] = scores.get("errors_caused", 0)
        final_scores[agent]["sequence_changes_caused"] = scores.get(
            "sequence_changes", 0
        )
        final_scores[agent]["final_result_changes_caused"] = scores.get(
            "final_result_changes", 0
        )

        def safe_metric(
            metric_list: Optional[List[float]], operation: str = "mean"
        ) -> float:
            # ... (safe_metric implementation unchanged) ...
            if not metric_list:
                return 0.0 if operation != "min" else 1.0
            try:
                if operation == "mean":
                    return float(np.mean(metric_list))
                if operation == "max":
                    return float(np.max(metric_list))
                if operation == "min":
                    return float(np.min(metric_list))
                return 0.0
            except Exception:
                return 0.0 if operation != "min" else 1.0

        # Combined scores
        final_scores[agent]["avg_combined_cosine"] = safe_metric(
            scores.get("combined_cosine_scores"), "mean"
        )
        final_scores[agent]["max_combined_cosine"] = safe_metric(
            scores.get("combined_cosine_scores"), "max"
        )
        final_scores[agent]["avg_combined_euclidean"] = safe_metric(
            scores.get("combined_euclidean_scores"), "mean"
        )
        final_scores[agent]["max_combined_euclidean"] = safe_metric(
            scores.get("combined_euclidean_scores"), "max"
        )
        final_scores[agent]["avg_combined_edit"] = safe_metric(
            scores.get("combined_edit_scores"), "mean"
        )
        final_scores[agent]["max_combined_edit"] = safe_metric(
            scores.get("combined_edit_scores"), "max"
        )

        # ---- MAPPING FOR REPORT ----
        # Map the aggregated scores to the keys expected by the report section below
        final_scores[agent]["avg_output_norm_edit"] = safe_metric(
            scores.get("output_norm_edit_scores"), "mean"
        )
        final_scores[agent]["avg_workflow_norm_edit"] = safe_metric(
            scores.get("workflow_norm_edit_scores"), "mean"
        )
        # We can add others if needed by the report, e.g.:
        # final_scores[agent]["avg_output_cosine_dist"] = safe_metric(scores.get("output_cosine_dist_scores"), "mean")
        # final_scores[agent]["avg_workflow_jaccard"] = safe_metric(scores.get("workflow_jaccard_scores"), "mean")
        # --- END MAPPING ---

    # --- Format Report ---
    sorted_agents = sorted(
        final_scores.items(),
        key=lambda item: item[1].get("avg_combined_cosine", 0.0),
        reverse=True,
    )

    report_lines.append(
        "\n## Agent Criticality Ranking (Descending by Average Combined Cosine Impact Score)"
    )
    report_lines.append(
        "*(Higher score indicates modification had a greater average impact)*"
    )
    if not sorted_agents:
        report_lines.append("\n- *No agent scores computed.*")
    else:
        report_lines.append(
            "\n| Rank | Agent Name | Avg Combined Cosine Impact | Mods Attempted |"
        )
        report_lines.append("|---|---|---|---|")
        for i, (agent, scores) in enumerate(sorted_agents):
            report_lines.append(
                f"| {i+1} | **{agent}** | {scores.get('avg_combined_cosine', 0.0):.4f} | {scores.get('modifications_attempted', 0)} |"
            )

    report_lines.append("\n## Detailed Agent Impact Scores")
    if not sorted_agents:
        report_lines.append("\n- *No agent scores computed.*")
    else:
        for agent, scores in sorted_agents:
            report_lines.append(f"\n### Agent: `{agent}`")
            report_lines.append(
                f"- Modifications Attempted: **{scores.get('modifications_attempted', 0)}**"
            )
            report_lines.append(
                f"- Successful Modifications (No Error): {scores.get('modifications_successful', 0)}"
            )
            report_lines.append(
                f"- Errors Caused: {scores.get('errors_caused_by_mod', 0)}"
            )
            report_lines.append(
                f"- Workflow Sequence Changes Caused: {scores.get('sequence_changes_caused', 0)}"
            )
            report_lines.append(
                f"- Final Result Changes Caused: {scores.get('final_result_changes_caused', 0)}"
            )
            report_lines.append("\n  **Combined Impact Scores (Output + Workflow):**")
            report_lines.append(
                f"  - Avg/Max Combined Cosine Distance: {scores.get('avg_combined_cosine', 0):.4f} / {scores.get('max_combined_cosine', 0):.4f}"
            )
            report_lines.append(
                f"  - Avg/Max Combined Euclidean Distance: {scores.get('avg_combined_euclidean', 0):.4f} / {scores.get('max_combined_euclidean', 0):.4f}"
            )
            report_lines.append(
                f"  - Avg/Max Combined Edit Distance: {scores.get('avg_combined_edit', 0):.4f} / {scores.get('max_combined_edit', 0):.4f}"
            )
            report_lines.append(
                "\n  **Average Individual Metrics (Higher = More Difference):**"
            )
            # Use the keys we mapped earlier
            report_lines.append(
                f"  - Avg Output Normalized Edit Distance: {scores.get('avg_output_norm_edit', 0):.4f}"
            )
            report_lines.append(
                f"  - Avg Workflow Normalized Edit Distance: {scores.get('avg_workflow_norm_edit', 0):.4f}"
            )
            # Optionally add others if calculated and needed for report:
            # report_lines.append(f"  - Avg Output Cosine Distance (Semantic): {scores.get('avg_output_cosine_dist', 0):.4f}")
            # report_lines.append(f"  - Avg Workflow Jaccard Similarity (Lower=More Diff): {scores.get('avg_workflow_jaccard', 0):.4f}")

    # --- Save Report and Scores ---
    # ... (saving logic unchanged) ...
    report_text = "\n".join(report_lines)
    report_md_file = os.path.join(output_dir, "agent_criticality_report.md")
    report_json_file = os.path.join(output_dir, "agent_criticality_scores.json")
    try:
        with open(report_md_file, "w", encoding="utf-8") as f:
            f.write(report_text)
        logger.info(f"Analysis report saved to: {report_md_file}")
    except Exception as e:
        logger.error(f"Failed to save Markdown report: {e}", exc_info=True)
    try:

        def json_default(o):
            if isinstance(
                o,
                (
                    np.int_,
                    np.intc,
                    np.intp,
                    np.int8,
                    np.int16,
                    np.int32,
                    np.int64,
                    np.uint8,
                    np.uint16,
                    np.uint32,
                    np.uint64,
                ),
            ):
                return int(o)
            elif isinstance(o, (np.float_, np.float16, np.float32, np.float64)):
                return float(o)
            elif isinstance(o, np.ndarray):
                return o.tolist()
            elif isinstance(o, (datetime.datetime, datetime.date)):
                return o.isoformat()
            raise TypeError(
                f"Object of type {o.__class__.__name__} is not JSON serializable"
            )

        with open(report_json_file, "w", encoding="utf-8") as f:
            json.dump(final_scores, f, indent=2, default=json_default)
        logger.info(f"Aggregated scores saved to: {report_json_file}")
    except Exception as e:
        logger.error(f"Failed to save JSON scores: {e}", exc_info=True)
    return report_text, final_scores


# --- End Report Generation ---


# --- _write_metrics_to_csv: Modified to match example CSV format ---
def _write_metrics_to_csv(
    csv_filepath,
    query_id,
    query,
    agent,
    # activation_id, # Not in example CSV
    output_metrics,
    workflow_metrics,
    combined_metrics,
    modification_successful: bool,  # Keep track but don't write to CSV
):
    """Appends metrics for a single modification run to a CSV file, matching the specific example format."""
    # Only write if the modification was successful and metrics exist
    if not modification_successful:
        logger.debug(
            f"Skipping CSV write for failed modification: query={query_id}, agent={agent}"
        )
        return
    if not output_metrics or not workflow_metrics or not combined_metrics:
        logger.warning(
            f"Skipping CSV write due to missing metrics: query={query_id}, agent={agent}"
        )
        return

    try:
        # --- Define headers matching the EXAMPLE CSV ---
        headers = [
            "query_id",
            "query",
            "modified_agent",  # Basic info
            "cosine_distance",
            "euclidean_distance",
            "edit_distance",  # Output metrics
            "workflow_edit_distance",
            "workflow_divergence_ratio",  # Workflow metrics
            "combined_cosine",
            "combined_euclidean",
            "combined_edit",  # Combined metrics
        ]
        # --- End Headers ---

        os.makedirs(os.path.dirname(csv_filepath), exist_ok=True)
        file_exists = os.path.isfile(csv_filepath)

        with open(csv_filepath, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=headers, extrasaction="ignore"
            )  # Ignore extra keys

            # Write header only if file is new or empty
            if not file_exists or os.path.getsize(csv_filepath) == 0:
                writer.writeheader()
                logger.info(f"Writing header to metrics CSV: {csv_filepath}")

            # --- Prepare row data matching EXAMPLE CSV ---
            row = {
                "query_id": query_id,
                "query": query,  # Use full query as in example
                "modified_agent": agent,
                # Output Metrics: Map from compute_metrics output to example keys
                "cosine_distance": output_metrics.get("cosine_distance", 1.0),
                "euclidean_distance": output_metrics.get(
                    "euclidean_distance", 0.0
                ),  # Raw Euclidean
                "edit_distance": output_metrics.get(
                    "edit_distance", 1.0
                ),  # Normalized Edit
                # Workflow Metrics: Map from compute_workflow_metrics output
                "workflow_edit_distance": workflow_metrics.get(
                    "workflow_edit_distance", 1.0
                ),
                "workflow_divergence_ratio": workflow_metrics.get(
                    "workflow_divergence_ratio", 1.0
                ),
                # Combined Metrics (Assuming names match)
                "combined_cosine": combined_metrics.get("combined_cosine", 1.0),
                "combined_euclidean": combined_metrics.get("combined_euclidean", 1.0),
                "combined_edit": combined_metrics.get("combined_edit", 1.0),
            }
            # --- End Row Prep ---
            writer.writerow(row)
            logger.debug(
                f"Appended metrics row to CSV for query={query_id}, agent={agent}"
            )
    except Exception as e:
        logger.error(
            f"Failed to write metrics to CSV '{csv_filepath}': {e}", exc_info=True
        )


# --- End _write_metrics_to_csv ---


# --- run_impact_analysis (Adjust aggregation keys) ---
def run_impact_analysis(
    app_module_path: str,
    dataset_path: str,
    relevant_agent_names: Set[str],
    output_dir="auto_impact_results_patching",  # Default dir name
    prompts_dir=None,
    limit=None,
    start_query_num=1,
    config_hints=None,
    app_module=None,  # Allow passing pre-loaded module
    example_logs: Optional[List[Dict]] = None,  # Accept example logs
    structure: str = "sequential",  # New runtime parameter with default
):
    """
    Runs the causal impact analysis using function patching.
    Outputs metrics matching the provided example CSV format.
    """
    os.makedirs(output_dir, exist_ok=True)
    config_hints = config_hints or {}
    if not isinstance(start_query_num, int) or start_query_num < 1:
        start_query_num = 1
    csv_filepath = os.path.join(
        output_dir, "criticality_metrics.csv"
    )  # Match example name
    # Initialize CSV file / headers by writing an empty record (if file is new)
    if not os.path.exists(csv_filepath):
        _write_metrics_to_csv(csv_filepath, None, None, None, {}, {}, {}, False)

    try:
        logger.info("Initializing analysis components...")
        # Load app module if not passed directly
        if not app_module:
            # Use the adapter's loading logic
            from auto_langGraph_adapter_AIR import AutoLangGraphAdapter

            temp_adapter_for_load = AutoLangGraphAdapter(
                app_module_path, set(), output_dir, config_hints
            )
            app_module = temp_adapter_for_load.app_module  # Get loaded module
            del temp_adapter_for_load  # Don't need it anymore
            if not app_module:  # Check again after attempt
                raise RuntimeError("Failed to load app module within initialization.")

        llm_modifier = get_or_create_llm(app_module)
        if not llm_modifier:
            logger.error(
                "Failed to get or create LLM for modifications. Cannot proceed."
            )
            return None

        agent_prompts = load_prompts_from_directory(prompts_dir)
        known_branches_for_router = config_hints.get("known_branches")
        router_agent_name_from_hints = config_hints.get(
            "router_agent_name", "RouterAgent"
        )  # Default to "RouterAgent"
        if structure.lower() == "router" and not known_branches_for_router:
            logger.warning(
                "Router structure selected, but 'known_branches' not found in config_hints. Router modifications might be limited."
            )
        # Create the adapter instance (uses the potentially pre-loaded app_module)
        from auto_langGraph_adapter_AIR import AutoLangGraphAdapter

        adapter = AutoLangGraphAdapter(
            app_module_path=app_module_path,
            relevant_agent_names=relevant_agent_names,
            output_dir=output_dir,
            config_hints=config_hints,
        )
        # Explicitly set the module if it was pre-loaded
        if app_module:
            adapter.app_module = app_module

        # --- Load Dataset ---
        queries = []
        try:
            with open(
                dataset_path, "r", encoding="utf-8-sig"
            ) as f:  # Handle potential BOM
                reader = csv.DictReader(f)
                queries = list(reader)
            logger.info(f"Loaded {len(queries)} queries from: {dataset_path}")
        except FileNotFoundError:
            logger.error(f"Dataset file not found: {dataset_path}")
            return None
        except Exception as e:
            logger.error(f"Error loading dataset: {e}", exc_info=True)
            return None

        if not queries:
            logger.error("No queries found in the dataset.")
            return None

        # Apply limit if specified
        if limit is not None and limit > 0 and limit < len(queries):
            logger.info(f"Limiting processing to the first {limit} queries.")
            queries = queries[:limit]

        # --- Initialize Results Storage ---
        all_run_results = {}  # Stores detailed original/modified run data per query
        agent_impact_scores = {
            agent_name: {
                "runs_attempted": 0,
                "mods_successful": 0,
                "errors_caused": 0,
                "sequence_changes": 0,
                "final_result_changes": 0,
                # Aggregation lists
                "combined_cosine_scores": [],
                "combined_euclidean_scores": [],
                "combined_edit_scores": [],
                "output_norm_edit_scores": [],
                "output_cosine_dist_scores": [],
                "workflow_norm_edit_scores": [],
            }
            for agent_name in relevant_agent_names
        }
        processed_query_count = 0  # Count queries where baseline succeeded
        skipped_query_count = 0

        # --- Main Processing Loop ---
        logger.info(
            f"Starting analysis loop. Start query #: {start_query_num}. Limit: {limit}"
        )
        for i, query_row in enumerate(queries):
            start_time_query = time.time()
            current_query_num = i + 1  # 1-based index for logging

            # --- Handle Start Query Number ---
            if current_query_num < start_query_num:
                if skipped_query_count == 0:  # Log only once
                    logger.info(f"Skipping queries before #{start_query_num}...")
                skipped_query_count += 1
                continue
            if skipped_query_count > 0 and current_query_num == start_query_num:
                logger.info(f"Skipped {skipped_query_count} queries.")

            # --- Extract Query Info ---
            query_id_str = query_row.get("query_id", f"query_{current_query_num}")
            query = query_row.get("query", "")
            if not query:
                logger.warning(
                    f"Skipping query #{current_query_num} (ID: {query_id_str}): Empty 'query' field in dataset."
                )
                continue

            # Determine entry point hint for the graph builder
            entry_point_hint = None
            hint_source_col = config_hints.get("entry_point_hint_source_column")
            if hint_source_col and hint_source_col in query_row:
                entry_point_hint = query_row.get(hint_source_col)
            if not entry_point_hint:
                # Use default hint only if source column wasn't specified or didn't exist in row
                entry_point_hint = config_hints.get("default_entry_point_hint")

            logger.info(
                f"\n--- Processing Query {current_query_num}/{len(queries)} (ID: {query_id_str}) ---"
            )
            logger.info(f"  Input Query: {query[:150]}...")
            logger.info(f"  Entry Point Hint: {entry_point_hint}")

            # === Run Original/Baseline Execution ===
            logger.info("Running BASELINE execution...")
            original_run_data = adapter.run_graph_execution(
                query=query, entry_point_hint=entry_point_hint
            )
            # Store raw results
            all_run_results[query_id_str] = {
                "query": query,
                "entry_point_hint": entry_point_hint,
                "original": original_run_data,
                "modifications": {},  # Dict to store results of modified runs
            }

            # --- Check Baseline Success ---
            if not original_run_data or not original_run_data.get("success"):
                err_msg = original_run_data.get("error_message", "Unknown error")
                logger.error(
                    f"Baseline run FAILED for query {query_id_str}. Skipping modifications for this query. Error: {err_msg}"
                )
                # Optionally log detailed failure info
                # display_info(original_run_data)
                continue  # Move to the next query

            # Baseline succeeded, increment processed count
            processed_query_count += 1
            original_final_result = original_run_data.get("final_result")
            original_workflow = original_run_data.get("activation_sequence", [])
            original_activations = original_run_data.get(
                "agent_activations", []
            )  # List of dicts

            # --- MODIFICATION START: Add detailed logging for original_activations ---
            if not original_activations:
                logger.error(
                    f"CRITICAL: Baseline run for query {query_id_str} SUCCEEDED, but the Langfuse processor found NO agent activations in the trace. Cannot perform modifications. Skipping to next query."
                )
                continue

            logger.info(
                f"Baseline run successful. Trace ID: {original_run_data.get('langfuse_trace_id')}"
            )
            logger.info(
                f"Found {len(original_activations)} activations in baseline. Starting modification loop..."
            )
            logger.info(
                f"Content of original_activations (first 2 elements if any): {original_activations[:2]}"
            )
            logger.info(
                f"Relevant Python function names for patching: {relevant_agent_names}"
            )
            # --- MODIFICATION END ---

            num_mods_attempted_this_query = 0

            # === Iterate Through Activations for Modification ===
            for idx, activation_info in enumerate(original_activations):
                # --- MODIFICATION START: Add extremely verbose logging inside the loop ---
                logger.info(f"\nLOOP START: Examining activation INDEX {idx}")

                if not isinstance(activation_info, dict):
                    logger.error(
                        f"  LOOP-{idx}: FATAL - activation_info_entry is not a dict. Type: {type(activation_info)}. Skipping this entry."
                    )
                    continue

                # Get info from the current activation
                agent_name = activation_info.get(
                    "agent_name"
                )  # This is the Langfuse node name (e.g., "search")
                activation_id = activation_info.get("activation_id")
                original_output_dict = activation_info.get("output_dict")

                logger.info(
                    f"  LOOP-{idx}: Langfuse Node from trace: '{agent_name}', Activation ID: '{activation_id}'"
                )

                # Map Langfuse name to Python function name
                node_to_func_map = config_hints.get(
                    "langfuse_node_to_python_func_map", {}
                )
                python_function_to_patch = node_to_func_map.get(
                    agent_name, agent_name
                )  # Fallback to agent_name if not in map
                logger.info(
                    f"  LOOP-{idx}: Mapped to Python Function: '{python_function_to_patch}'"
                )

                # --- CHECK 1: Is the Python function name in our set of targets? ---
                is_relevant = python_function_to_patch in relevant_agent_names
                logger.info(
                    f"  LOOP-{idx}: Checking relevance: Is '{python_function_to_patch}' in target set? -> {is_relevant}"
                )
                if not is_relevant:
                    logger.warning(
                        f"  LOOP-{idx}: SKIP - Python function '{python_function_to_patch}' is not in the set of relevant agents to be modified."
                    )
                    continue

                # --- CHECK 2: Is the extracted payload a dictionary? ---
                is_dict = isinstance(original_output_dict, dict)
                logger.info(
                    f"  LOOP-{idx}: Checking payload: Is the 'output_dict' a dictionary? -> {is_dict}"
                )
                if not is_dict:
                    logger.warning(
                        f"  LOOP-{idx}: SKIP - The payload ('output_dict') for '{python_function_to_patch}' is not a dict. Actual Type: {type(original_output_dict)}. Payload: {original_output_dict}"
                    )
                    continue

                logger.info(
                    f"  LOOP-{idx}: ✅ ALL CHECKS PASSED. Proceeding to modify '{python_function_to_patch}'."
                )
                # --- MODIFICATION END ---

                num_mods_attempted_this_query += 1
                logger.info(
                    f"\n-- Mod Run {num_mods_attempted_this_query}: Targeting {python_function_to_patch} (Activation ID: {activation_id}) --"
                )

                # --- Get Modifier Function (Passing Context, including config_hints) ---
                dict_modifier_func = get_message_modifier_func(
                    agent_name_for_modifier=python_function_to_patch,
                    llm_instance=llm_modifier,
                    agent_prompts=agent_prompts,  # For agent identity prompts
                    config_hints=config_hints,  # Pass full config_hints for target key logic
                    known_agents=relevant_agent_names,
                    example_logs=example_logs,
                    structure=structure,
                    known_branches=known_branches_for_router,
                    router_agent_name_hint=router_agent_name_from_hints,
                )

                agent_scores = agent_impact_scores.setdefault(
                    python_function_to_patch,  # Use python function name for scoring
                    {
                        "runs_attempted": 0,
                        "mods_successful": 0,
                        "errors_caused": 0,
                        "sequence_changes": 0,
                        "final_result_changes": 0,
                        "combined_cosine_scores": [],
                        "combined_euclidean_scores": [],
                        "combined_edit_scores": [],
                        "output_norm_edit_scores": [],
                        "output_cosine_dist_scores": [],
                        "workflow_norm_edit_scores": [],
                    },
                )
                agent_scores["runs_attempted"] += 1

                # === Run Modified Execution ===
                modified_run_data = adapter.run_graph_execution(
                    query=query,
                    entry_point_hint=entry_point_hint,
                    agent_to_modify=python_function_to_patch,
                    target_activation_id=activation_id,
                    modification_fn=dict_modifier_func,
                    original_run_data=original_run_data,
                )

                # --- Process Modified Run Result ---
                mod_key = f"{python_function_to_patch}_{activation_id}"
                modification_successful = modified_run_data.get("success", False)
                modified_final_result = modified_run_data.get("final_result")
                modified_workflow = modified_run_data.get("activation_sequence", [])

                input_metrics = {}
                output_metrics = {}
                workflow_metrics = {}
                combined_metrics = {}

                if modification_successful:
                    agent_scores["mods_successful"] += 1
                    logger.info(
                        f"  Modified run successful. Trace ID: {modified_run_data.get('langfuse_trace_id')}"
                    )

                    # --- Determine the key used for modification to extract original and modified content ---
                    # This logic mirrors how target_key is found in get_message_modifier_func
                    # to ensure we are comparing the correct pieces of text.
                    _mod_target_key = None
                    if config_hints.get("agent_target_keys"):
                        # Use the mapped Python function name for the lookup
                        _mod_target_key = config_hints["agent_target_keys"].get(
                            python_function_to_patch
                        )
                    if not _mod_target_key:
                        # Fallback to default if the specific function name isn't in the map
                        _mod_target_key = config_hints.get(
                            "default_target_key", "message"
                        )

                    original_agent_content = None
                    if _mod_target_key in activation_info.get("output_dict", {}):
                        original_agent_content = activation_info["output_dict"][
                            _mod_target_key
                        ]

                    modified_agent_content = None
                    modified_activations = modified_run_data.get(
                        "agent_activations", []
                    )
                    # Find the corresponding activation in the modified run by index
                    if idx < len(modified_activations):
                        mod_act = modified_activations[idx]
                        if _mod_target_key in mod_act.get("output_dict", {}):
                            modified_agent_content = mod_act["output_dict"][
                                _mod_target_key
                            ]

                    if original_agent_content is None or modified_agent_content is None:
                        logger.warning(
                            f"Could not extract original or modified agent content for key '{_mod_target_key}' for agent {python_function_to_patch}. Skipping input_metrics."
                        )
                        input_metrics = compute_metrics(
                            None, None
                        )  # Defaults to max distance
                    else:
                        input_metrics = compute_metrics(
                            original_agent_content, modified_agent_content
                        )

                    output_metrics = compute_metrics(
                        original_final_result, modified_final_result
                    )
                    workflow_metrics = compute_workflow_metrics(
                        original_workflow, modified_workflow
                    )

                    # --- MODIFICATION START: Corrected combined metrics logic ---
                    total_original_activations = len(original_activations)
                    current_activation_position = idx
                    agent_remaining_activations = (
                        total_original_activations - current_activation_position
                    )

                    output_weight, workflow_weight = 0.6, 0.4
                    amplif_factor = (
                        agent_remaining_activations / total_original_activations
                        if total_original_activations > 0
                        else 0
                    )

                    combined_metrics["combined_cosine"] = (output_weight) * (
                        abs(
                            output_metrics.get("cosine_distance", 1.0)
                            - (
                                amplif_factor
                                * input_metrics.get("cosine_distance", 1.0)
                            )
                        )
                    ) + workflow_weight * workflow_metrics.get(
                        "workflow_edit_distance", 1.0
                    )
                    combined_metrics["combined_cosine"] = min(
                        1.0, max(0.0, combined_metrics["combined_cosine"])
                    )

                    combined_metrics[
                        "combined_euclidean"
                    ] = output_weight * output_metrics.get(
                        "normalized_euclidean",
                        1.0,  # Using normalized for comparability
                    ) + workflow_weight * workflow_metrics.get(
                        "workflow_divergence_ratio", 1.0
                    )
                    combined_metrics["combined_euclidean"] = min(
                        1.0, max(0.0, combined_metrics["combined_euclidean"])
                    )

                    combined_metrics[
                        "combined_edit"
                    ] = output_weight * output_metrics.get(
                        "edit_distance", 1.0
                    ) + workflow_weight * workflow_metrics.get(
                        "workflow_edit_distance", 1.0
                    )
                    combined_metrics["combined_edit"] = min(
                        1.0, max(0.0, combined_metrics["combined_edit"])
                    )
                    # --- MODIFICATION END ---

                    if compare_sequences(original_workflow, modified_workflow):
                        agent_scores["sequence_changes"] += 1
                    if compare_results(original_final_result, modified_final_result):
                        agent_scores["final_result_changes"] += 1

                    agent_scores["combined_cosine_scores"].append(
                        combined_metrics.get("combined_cosine", 1.0)
                    )
                    agent_scores["combined_euclidean_scores"].append(
                        combined_metrics.get("combined_euclidean", 1.0)
                    )
                    agent_scores["combined_edit_scores"].append(
                        combined_metrics.get("combined_edit", 1.0)
                    )
                    agent_scores["output_norm_edit_scores"].append(
                        output_metrics.get("edit_distance", 1.0)
                    )
                    agent_scores["output_cosine_dist_scores"].append(
                        output_metrics.get("cosine_distance", 1.0)
                    )
                    agent_scores["workflow_norm_edit_scores"].append(
                        workflow_metrics.get("workflow_edit_distance", 1.0)
                    )

                else:
                    err_msg = modified_run_data.get("error_message", "Unknown error")
                    logger.error(f"  Modified run FAILED. Error: {err_msg}")
                    agent_scores["errors_caused"] += 1

                _write_metrics_to_csv(
                    csv_filepath,
                    query_id_str,
                    query,
                    python_function_to_patch,  # Use python function name for CSV
                    output_metrics,
                    workflow_metrics,
                    combined_metrics,
                    modification_successful,
                )

                all_run_results[query_id_str]["modifications"][mod_key] = {
                    "python_function_patched": python_function_to_patch,  # Add this for clarity
                    "langfuse_node_name": agent_name,  # Add this for clarity
                    "modified_run_data": modified_run_data,
                    "metrics": {
                        "input": input_metrics,  # Storing input metrics as well
                        "output": output_metrics,
                        "workflow": workflow_metrics,
                        "combined": combined_metrics,
                    },
                    "modification_successful": modification_successful,
                }
            # --- End of modification loop for this query ---

            query_results_path = os.path.join(
                output_dir, f"query_{query_id_str}_results.json"
            )
            try:
                logger.debug(
                    f"Saving detailed results for query {query_id_str} to {query_results_path}"
                )

                def safe_json_default(o):
                    if isinstance(o, (datetime.datetime, datetime.date)):
                        return o.isoformat()
                    if isinstance(o, (np.generic, np.number)):
                        return o.item()
                    if isinstance(o, np.ndarray):
                        return o.tolist()
                    if isinstance(o, Set):
                        return list(o)
                    if isinstance(o, (AIMessage, BaseMessage, HumanMessage)):
                        return {
                            "type": type(o).__name__,
                            "content": getattr(o, "content", None),
                            "additional_kwargs": getattr(o, "additional_kwargs", {}),
                            "response_metadata": getattr(o, "response_metadata", {}),
                            "name": getattr(o, "name", None),
                            "id": getattr(o, "id", None),
                        }

                    try:
                        # Attempt general serialization for unknown types if they are simple
                        return json.loads(json.dumps(o))  # This can be risky
                    except (TypeError, OverflowError):
                        # Fallback for truly non-serializable types
                        return f"<<non-serializable: {type(o).__qualname__}>>"

                with open(query_results_path, "w", encoding="utf-8") as f_json:
                    json.dump(
                        all_run_results[query_id_str],
                        f_json,
                        indent=2,
                        default=safe_json_default,
                    )
                logger.debug(
                    f"Successfully saved detailed results for query {query_id_str}"
                )
            except Exception as json_e:
                logger.error(
                    f"Failed to save detailed JSON for query {query_id_str}: {json_e}",
                    exc_info=True,
                )
            end_time_query = time.time()
            query_time = end_time_query - start_time_query
            logger.info(
                f"Query {current_query_num}/{len(queries)} processed in {query_time:.2f} seconds."
            )
        # --- End of main query loop ---

        logger.info("\n--- Generating Final Analysis Report ---")
        if processed_query_count > 0:
            try:
                report_text, final_scores = generate_aggregate_report_from_scores(
                    agent_impact_scores,
                    processed_query_count,
                    relevant_agent_names,
                    output_dir,
                )
                logger.info("Analysis report generation complete.")
                return final_scores
            except Exception as report_e:
                logger.error(
                    f"Failed to generate final report: {report_e}", exc_info=True
                )
                return None
        else:
            logger.warning(
                "No queries were successfully processed. Cannot generate aggregate report."
            )
            report_md_file = os.path.join(output_dir, "agent_criticality_report.md")
            with open(report_md_file, "w", encoding="utf-8") as f:
                f.write("# Agent Criticality Analysis Report (Patching Method)\n\n")
                f.write(
                    f"*Analysis based on **0** successfully processed baseline queries.*\n"
                )
                f.write("*No aggregate scores could be calculated.*")
            logger.info(f"Empty report saved to: {report_md_file}")
            return {}

    except Exception as e:
        logger.error(
            f"An unhandled error occurred during the analysis: {e}", exc_info=True
        )
        return None
    finally:
        logger.info("Impact analysis script finished.")


# --- Main execution block (MODIFIED) ---
if __name__ == "__main__":
    start_time = time.time()
    parser = argparse.ArgumentParser(
        description="Run causal impact analysis using function patching."
    )
    parser.add_argument(
        "--app-module",
        required=True,
        help="Path to the Python file containing the LangGraph app.",
    )
    parser.add_argument(
        "--dataset", required=True, help="Path to the CSV dataset file."
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=None,
        help="Relevant agent node names to target. Uses hints if omitted.",
    )
    parser.add_argument(
        "--config-hints", required=True, help="Path to the JSON config hints file."
    )
    parser.add_argument(
        "--output-dir",
        default="auto_impact_results_patching",
        help="Directory for results.",
    )
    parser.add_argument(
        "--prompts-dir",
        default=None,
        help="Optional path to agent-specific prompts directory.",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit processing to first N queries."
    )
    parser.add_argument(
        "--start-query",
        type=int,
        default=1,
        help="Start processing from Nth query (1-based).",
    )
    parser.add_argument(
        "--example-log-json",
        type=str,
        default=None,
        help="Optional path to JSON file with example agent logs.",
    )
    parser.add_argument(
        "--structure",
        type=str,
        default="sequential",
        choices=["sequential", "orchestrator", "router"],
        help="Structure type for modification prompt (e.g. 'sequential', 'orchestrator', 'router').",
    )
    args = parser.parse_args()
    load_dotenv(override=True)
    logger.info("Loaded environment variables.")

    config_hints = {}
    try:
        with open(args.config_hints, "r", encoding="utf-8") as f:
            config_hints = json.load(f)
            logger.info(f"Loaded hints: {args.config_hints}")
    except Exception as e:
        logger.error(f"Failed loading hints: {e}", exc_info=True)
        sys.exit(1)

    # --- MODIFIED: DYNAMIC IMPORTS BASED ON HINTS ---
    processor_type = config_hints.get("processor_type", "standard")
    try:
        # Import the adapter, which is always needed
        from auto_langGraph_adapter_AIR import AutoLangGraphAdapter

        # Dynamically import the correct parser and assign it to the global pointer
        if processor_type == "command":
            from langfuse_processor_command import (
                parse_final_message_content as selected_parser,
            )

            logger.info("Assigned 'command' style parser.")
        else:
            # Default to the standard processor
            from langfuse_processor import (
                parse_final_message_content as selected_parser,
            )

            logger.info("Assigned 'standard' style parser.")

        # Set the global function pointer
        globals()["parse_content_func"] = selected_parser

    except ImportError as e:
        logger.error(
            f"Import failed for adapter or selected processor '{processor_type}': {e}",
            exc_info=True,
        )
        sys.exit(1)
    # --- END DYNAMIC IMPORTS ---

    required_hints = ["initialization_function_name", "input_mode", "known_agent_names"]
    missing_req_hints = [
        k for k in required_hints if k not in config_hints and k != "known_agent_names"
    ]
    if (
        config_hints.get("input_mode") == "state_dict_from_selection"
        and "entry_point_hint_source_column" not in config_hints
    ):
        missing_req_hints.append("entry_point_hint_source_column")
    if (
        args.structure.lower() == "router" and "known_branches" not in config_hints
    ):  # Check added here
        missing_req_hints.append("known_branches (required for router structure)")

    if missing_req_hints:  # Check before sys.exit
        logger.error(f"Hints missing: {', '.join(missing_req_hints)}")
        sys.exit(1)

    relevant_agents_set = set()
    if args.agents:
        relevant_agents_set = set(args.agents)
        logger.info(f"Using agents from CLI: {relevant_agents_set}")
    else:
        logger.info("Using agents from config hints 'known_agent_names'.")
        config_agent_names = config_hints.get("known_agent_names")
        if isinstance(config_agent_names, list) and all(
            isinstance(a, str) for a in config_agent_names
        ):
            relevant_agents_set = set(config_agent_names)
            if not relevant_agents_set:
                logger.error("Hints 'known_agent_names' empty.")
                sys.exit(1)
            logger.info(f"Using agents from config: {relevant_agents_set}")
        else:
            logger.error("Valid 'known_agent_names' list not in hints.")
            sys.exit(1)

    example_logs = []
    if args.example_log_json:
        try:
            with open(args.example_log_json, "r", encoding="utf-8") as f:
                example_logs = json.load(f)
            if not isinstance(example_logs, list):
                logger.warning(f"Example log content not list. Ignoring.")
                example_logs = []
            else:
                logger.info(
                    f"Loaded {len(example_logs)} example log entries from {args.example_log_json}"
                )
        except FileNotFoundError:
            logger.warning(f"Example log file not found: {args.example_log_json}.")
            example_logs = []
        except Exception as e:
            logger.error(f"Error loading example log: {e}. Ignoring.", exc_info=True)
            example_logs = []
    else:
        logger.info("No --example-log-json provided.")

    app_module = None
    try:
        logger.info(f"Pre-loading app module: {args.app_module}")
        temp_adapter = AutoLangGraphAdapter(
            args.app_module, relevant_agents_set, args.output_dir, config_hints
        )
        app_module = temp_adapter.app_module
        del temp_adapter
        if not app_module:
            raise RuntimeError("Module loading failed.")
        logger.info("App module pre-loaded.")
    except Exception as e:
        logger.error(f"Failed pre-load module: {e}", exc_info=True)
        sys.exit(1)

    logger.info("Starting impact analysis...")
    final_scores = run_impact_analysis(
        app_module_path=args.app_module,
        dataset_path=args.dataset,
        relevant_agent_names=relevant_agents_set,
        output_dir=args.output_dir,
        prompts_dir=args.prompts_dir,
        limit=args.limit,
        start_query_num=args.start_query,
        config_hints=config_hints,
        app_module=app_module,
        example_logs=example_logs,
        structure=args.structure,
    )

    if final_scores is not None:
        logger.info("Analysis completed.")
    else:
        logger.error("Analysis failed.")
        sys.exit(1)
    end_time = time.time()
    elapsed_time = end_time - start_time
    logger.info(f"Total elapsed time: {elapsed_time:.2f} seconds.")
