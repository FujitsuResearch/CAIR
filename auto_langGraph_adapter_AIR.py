import os, sys, inspect, json, importlib.util, time, logging, traceback, copy
from typing import Dict, List, Any, Optional, Tuple, Callable, Set
from functools import partial
import inspect

# --- Import Block 1: Essential Langfuse ---
try:
    from langfuse import Langfuse
    from langfuse.callback import CallbackHandler

    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False
    logging.error(
        "FATAL: Langfuse SDK (langfuse, langfuse.callback.CallbackHandler) not found or import failed."
    )

# --- Import Block 2: LangGraph Types (Best Effort) ---
try:
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.graph import END  # Needed for setting end node
    from langgraph.types import Command  # MODIFICATION: Import Command

    LANGGRAPH_SPECIFIC_TYPES_AVAILABLE = True
except ImportError:
    CompiledStateGraph = None  # type: ignore
    END = None  # type: ignore
    Command = None  # type: ignore
    LANGGRAPH_SPECIFIC_TYPES_AVAILABLE = False
    logging.warning(
        "Specific LangGraph types (e.g., CompiledStateGraph, END, Command) not found. Entry point modification might fail."
    )

# --- Import Block 3: Langfuse Processor ---
try:
    from langfuse_processor import process_langfuse_trace, display_info

    LANGFUSE_PROCESSOR_AVAILABLE = True
except ImportError:
    LANGFUSE_PROCESSOR_AVAILABLE = False
    logging.error("langfuse_processor.py Required for analysis.")
    # Making this non-fatal for adapter functionality, but analysis will fail later.


# --- Import Block 4: Langchain Core Messages ---
try:
    from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
except ImportError:
    logging.warning("langchain_core.messages not found. Using fallback classes.")

    class BaseMessage:  # type: ignore
        pass

    class HumanMessage:  # type: ignore
        def __init__(self, content, name=None):
            self.content = content
            self.name = name

    class AIMessage:  # type: ignore
        def __init__(self, content):
            self.content = content


# --- Standard Setup ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# --- REFACTORED Context-Aware Patching Helper ---
def create_contextual_patcher(
    agent_name: str,
    original_func: Callable,
    target_activation_id: str,
    modification_fn: Callable[[Dict], Dict],
    target_original_output: Dict,
    preceding_outputs_map: Dict[str, Dict],
    activation_order_map: Dict[Tuple[str, int], str],
    call_counters: Dict[str, int],
    config_hints: Optional[Dict[str, Any]] = None,
) -> Callable:
    """
    Creates a patch function that behaves differently based on the call context.
    It correctly reconstructs Command objects by treating the payload as the 'update'
    part and inferring the 'goto' part from config_hints or the payload itself.
    """
    config_hints = config_hints or {}
    if not callable(original_func):
        logger.error(f"CRITICAL: Original function for {agent_name} is not callable.")

        def error_func(*args, **kwargs):
            if Command and config_hints.get("agent_returns_command", {}).get(
                agent_name, False
            ):
                return Command(goto=END if END else "__end__")
            return {}

        return error_func

    preceding_ids = set(preceding_outputs_map.keys())
    returns_command_hint = config_hints.get("agent_returns_command", {}).get(
        agent_name, False
    )
    if returns_command_hint and not Command:
        logger.error(
            f"Patcher for '{agent_name}': Hinted to return Command, but Command type is unavailable."
        )
        returns_command_hint = False

    # --- NEW: Pre-calculate goto logic based on hints ---
    agent_goto_map = config_hints.get("agent_goto_map", {})
    is_supervisor = agent_name not in agent_goto_map
    supervisor_decision_key = config_hints.get("agent_target_keys", {}).get(
        agent_name, "next"
    )
    worker_static_goto = agent_goto_map.get(agent_name)

    # --- NEW: Identify container nodes ---
    container_nodes = set(config_hints.get("container_nodes", []))

    def contextual_patcher(*args, **kwargs) -> Any:
        call_counters[agent_name] = call_counters.get(agent_name, 0) + 1
        current_call_count = call_counters[agent_name]
        current_activation_id = activation_order_map.get(
            (agent_name, current_call_count)
        )

        logger.info(
            f"PATCHER '{agent_name}': Call #{current_call_count}, Mapped ID: {current_activation_id}, Target ID: {target_activation_id}"
        )

        if current_activation_id is None:
            logger.warning(
                f"PATCHER '{agent_name}': Call #{current_call_count} unmapped. Calling ORIGINAL."
            )
            return original_func(*args, **kwargs)

        if current_activation_id == target_activation_id:
            # This is the target node, apply modification. Logic is correct and unchanged.
            logger.info(
                f"PATCHER '{agent_name}': Applying MODIFICATION for {target_activation_id} (Call #{current_call_count})"
            )
            try:
                # ... (existing modification logic is correct) ...
                output_payload_to_modify = copy.deepcopy(target_original_output)
                modified_update_payload = modification_fn(output_payload_to_modify)
                if returns_command_hint and Command:
                    goto_node = None
                    if is_supervisor:
                        goto_node = modified_update_payload.get(
                            supervisor_decision_key, END if END else "__end__"
                        )
                    else:
                        goto_node = worker_static_goto or (END if END else "__end__")
                    logger.info(
                        f"Reconstructing Command for '{agent_name}' with MODIFIED payload, goto='{goto_node}'."
                    )
                    return Command(update=modified_update_payload, goto=goto_node)
                else:
                    return modified_update_payload
            except Exception as e:
                logger.error(
                    f"Error during modification for {agent_name}: {e}", exc_info=True
                )
                return original_func(*args, **kwargs)

        elif current_activation_id in preceding_ids:
            # --- MODIFIED LOGIC FOR PRECEDING NODES ---
            is_container = agent_name in container_nodes
            if is_container:
                # It's a container that precedes our target. We MUST re-execute it
                # to allow the target node inside it to be called.
                logger.info(
                    f"PATCHER '{agent_name}': Preceding node is a container. Calling ORIGINAL to enter subgraph."
                )
                return original_func(*args, **kwargs)
            else:
                # It's a simple preceding node, so direct return is safe and efficient.
                logger.info(
                    f"PATCHER '{agent_name}': Applying DIRECT RETURN for preceding simple node {current_activation_id} (Call #{current_call_count})"
                )
                stored_update_payload = copy.deepcopy(
                    preceding_outputs_map.get(current_activation_id, {})
                )
                if returns_command_hint and Command:
                    # ... (existing direct return logic for simple nodes is correct) ...
                    goto_node = None
                    if is_supervisor:
                        goto_node = stored_update_payload.get(
                            supervisor_decision_key, END if END else "__end__"
                        )
                    else:
                        goto_node = worker_static_goto or (END if END else "__end__")
                    logger.info(
                        f"Reconstructing Command for PRECEDING '{agent_name}' with goto='{goto_node}'."
                    )
                    return Command(update=stored_update_payload, goto=goto_node)
                else:
                    return stored_update_payload
            # --- END OF MODIFIED LOGIC ---

        else:
            # This node is after the target, call original. Logic is correct and unchanged.
            logger.info(
                f"PATCHER '{agent_name}': Activation {current_activation_id} is after target. Calling ORIGINAL."
            )
            return original_func(*args, **kwargs)

    return contextual_patcher


# --- End REFACTORED Helper ---


class AutoLangGraphAdapter:
    def __init__(
        self,
        app_module_path: str,
        relevant_agent_names: Set[str],  # These are Python function names to patch
        output_dir: str = "adapter_output",
        config_hints: Optional[Dict[str, Any]] = None,
    ):
        if not LANGFUSE_AVAILABLE:
            raise RuntimeError("Langfuse SDK is required but failed to import.")

        config_hints = (
            config_hints or {}
        )  # Ensure config_hints is a dict for checks below

        if not LANGGRAPH_SPECIFIC_TYPES_AVAILABLE:
            logging.warning(
                "Specific LangGraph types not fully available. Some functionalities might be limited."
            )

        # Check if Command type is available if any agent is hinted to return it
        if not Command and any(config_hints.get("agent_returns_command", {}).values()):
            logging.error(
                "Config hints indicate some agents return Command, but langgraph.types.Command "
                "could not be imported. Command reconstruction will fail for those agents."
            )
            # This is a critical setup issue if Command objects are expected.
            # Depending on strictness, could raise an error here.
            # For now, a strong warning, and the patcher will log errors if it tries to use Command.

        if not os.path.isfile(app_module_path):
            raise FileNotFoundError(f"App module not found: {app_module_path}")
        self.app_module_path = os.path.abspath(app_module_path)
        self.relevant_agent_names = relevant_agent_names
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.config_hints = config_hints
        self.app_module = None
        self._load_app_module()
        required_hints = ["initialization_function_name", "input_mode"]
        if not all(k in self.config_hints for k in required_hints):
            missing = [k for k in required_hints if k not in self.config_hints]
            raise ValueError(f"Missing required config_hints: {missing}")
        logger.info(f"Adapter initialized for module: {self.app_module_path}")
        logger.info(
            f"Relevant agent (Python function) names for patching: {self.relevant_agent_names}"
        )
        if not LANGFUSE_PROCESSOR_AVAILABLE:
            logger.warning(
                "Langfuse Processor not available. Trace analysis will fail."
            )

    def _load_app_module(self):
        # ... (no changes to this method, same as your provided version) ...
        if self.app_module:
            logger.debug("Module already loaded.")
            return
        module_dir = os.path.dirname(self.app_module_path)
        module_name = os.path.splitext(os.path.basename(self.app_module_path))[0]
        paths_to_add = [module_dir]
        parent_dir = os.path.dirname(module_dir)
        if parent_dir and parent_dir != module_dir:
            paths_to_add.append(parent_dir)
        for p in reversed(paths_to_add):
            if p and p not in sys.path:
                sys.path.insert(0, p)
                logger.debug(f"Added '{p}' to sys.path")
        if module_name in sys.modules:
            logger.warning(
                f"Module '{module_name}' already in sys.modules. Using existing."
            )
            self.app_module = sys.modules[module_name]
            return
        try:
            logger.info(
                f"Attempting to load module '{module_name}' from: {self.app_module_path}"
            )
            spec = importlib.util.spec_from_file_location(
                module_name, self.app_module_path
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create spec for module {module_name}")
            self.app_module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = self.app_module
            spec.loader.exec_module(self.app_module)
            logger.info(
                f"Successfully loaded application module: {self.app_module.__name__}"
            )
        except Exception as e:
            logger.exception(f"Error loading application module '{module_name}': {e}")
            self.app_module = None
            if (
                module_name in sys.modules
                and sys.modules[module_name] is self.app_module
            ):
                del sys.modules[module_name]
            raise ImportError(f"Failed to load module {module_name}: {e}") from e

    def _prepare_query_input(
        self, query: str, entry_point_hint: Optional[str]
    ) -> Dict[str, Any]:
        # ... (no changes to this method, same as your provided version) ...
        input_mode = self.config_hints.get("input_mode", "message_list")
        input_data = {}
        if input_mode == "state_dict_from_selection":
            selection_map = self.config_hints.get("selection_to_input_key_map", {})
            default_key = self.config_hints.get("default_input_key", "user_input")
            initial_state_key = selection_map.get(str(entry_point_hint), default_key)
            input_data = {initial_state_key: query}
        elif input_mode == "message_list":
            input_key = self.config_hints.get("input_message_key", "messages")
            try:
                input_data = {input_key: [HumanMessage(content=query)]}
            except NameError:
                input_data = {input_key: [{"role": "user", "content": query}]}
        else:
            input_key = "messages"
            try:
                input_data = {input_key: [HumanMessage(content=query)]}
            except NameError:
                input_data = {input_key: [{"role": "user", "content": query}]}

        base_state = self.config_hints.get("base_initial_state", {})
        if isinstance(base_state, dict):
            input_data.update(base_state)
        return input_data

    def _get_graph_builder_func(self) -> Callable:
        # ... (no changes to this method, same as your provided version) ...
        build_func_name = self.config_hints.get("initialization_function_name")
        if not build_func_name:
            raise ValueError("Hint 'initialization_function_name' missing.")
        if not self.app_module:
            try:
                logger.warning(
                    "Attempting to load app module within _get_graph_builder_func."
                )
                self._load_app_module()
            except Exception as e:
                raise RuntimeError(
                    "App module not loaded and reload failed in _get_graph_builder_func"
                ) from e
        if not self.app_module:
            raise RuntimeError(
                "App module is None in _get_graph_builder_func after load attempt."
            )

        builder_func = getattr(self.app_module, build_func_name, None)
        if not callable(builder_func):
            func_type = type(builder_func).__name__ if builder_func else "None"
            raise ValueError(
                f"Init func '{build_func_name}' not found or not callable in module. Found type: {func_type}"
            )
        return builder_func

    def run_graph_execution(
        self,
        query: str,
        entry_point_hint: Optional[str],
        agent_to_modify: Optional[str] = None,
        target_activation_id: Optional[str] = None,
        modification_fn: Optional[Callable[[Dict], Dict]] = None,
        original_run_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # --- This method's logic for identifying agents to patch,
        # --- calling create_contextual_patcher, and running the graph
        # --- remains largely the same as the version you provided that
        # --- handles Command objects (the one before this refactor request).
        # --- The key change is that create_contextual_patcher is now more general.

        is_modified_run = bool(agent_to_modify)

        run_type = "MODIFIED" if is_modified_run else "ORIGINAL"
        mod_target_info = (
            f" Mod Target Python func: {agent_to_modify} (ActID: {target_activation_id})"
            if is_modified_run
            else ""
        )
        logger.info(f"\n--- Running {run_type} Execution ---{mod_target_info}")

        if is_modified_run and (
            not target_activation_id
            or not modification_fn
            or not original_run_data
            or "agent_activations" not in original_run_data
            or not isinstance(original_run_data.get("agent_activations"), list)
        ):
            logger.error("Missing or invalid required arguments for modified run.")
            return {
                "success": False,
                "error_message": "Missing args for modified run.",
                "langfuse_trace_id": None,
                "modified_agent": agent_to_modify,
            }

        if not self.app_module:  # Module loading check
            logger.error("Application module is not loaded.")
            try:
                self._load_app_module()
            except Exception as e:
                return {
                    "success": False,
                    "error_message": f"App module not loaded and reload failed: {e}",
                    "langfuse_trace_id": None,
                }
            if not self.app_module:
                return {
                    "success": False,
                    "error_message": "App module not loaded after reload attempt",
                    "langfuse_trace_id": None,
                }

        application_instance = None
        final_state = None
        execution_error = None
        trace_id = None
        processed_data: Dict[str, Any] = {
            "success": False,
            "error_message": "Execution did not start",
            "langfuse_trace_id": None,
            "modified_agent": agent_to_modify,
        }
        run_config: Dict[str, Any] = {}  # Ensure run_config is always a dict
        original_functions: Dict[str, Callable] = {}

        call_counters: Dict[str, int] = {}
        activation_order_map: Dict[Tuple[str, int], str] = {}
        preceding_outputs_map: Dict[str, Dict] = {}
        target_original_output_payload: Dict[str, Any] = {}
        try:
            builder_func = self._get_graph_builder_func()

            # --- Get initial state template and prepare input (User's original logic) ---
            try:
                builder_signature = inspect.signature(builder_func)
                num_inputs = len(builder_signature.parameters)
                logger.debug(
                    f"Builder function '{builder_func.__name__}' takes {num_inputs} arguments."
                )
                # User's logic for calling the builder to get template - keep as is
                # This might need adjustment based on the specific app, but stick to user code for now
                if num_inputs > 2:
                    # Assuming builder returns (instance, template_state)
                    _, initial_state_template = builder_func(entry_point_hint, query)
                else:
                    _, initial_state_template = builder_func(query)
                    # User's single-arg logic

                if not isinstance(initial_state_template, dict):
                    logger.warning(
                        f"Builder function did not return a dict as state template. Type: {type(initial_state_template)}. Using empty dict."
                    )
                    initial_state_template = {}
                logger.info("Obtained initial state template.")
            except Exception as build_err:
                logger.error(
                    f"Failed to get initial state template using builder function call: {build_err}.",
                    exc_info=True,
                )
                # Keep user's reaction: raise error
                raise RuntimeError(
                    "Failed to obtain initial state structure from builder function."
                ) from build_err

            base_input = self._prepare_query_input(query, entry_point_hint)
            stream_initial_state = copy.deepcopy(initial_state_template)
            stream_initial_state.update(base_input)
            logger.debug(
                f"Prepared initial state for stream. Keys: {list(stream_initial_state.keys())}"
            )

            if (
                is_modified_run and original_run_data
            ):  # Ensure original_run_data is not None
                logger.info(
                    f"Preparing CONTEXTUAL function patching for Python function '{agent_to_modify}' (ActID: {target_activation_id})"
                )
                original_activations = original_run_data.get("agent_activations", [])
                logger.debug(
                    f"ADAPTER: config_hints used for map: {self.config_hints.get('langfuse_node_to_python_func_map')}"
                )
                logger.debug(
                    f"ADAPTER: Target Python func for patching: {agent_to_modify}"
                )
                logger.debug(
                    f"ADAPTER: Target Activation ID for patching: {target_activation_id}"
                )
                logger.debug(
                    f"ADAPTER: Number of activations in original_run_data for MODIFIED run setup: {len(original_activations)}"
                )
                if original_activations:
                    logger.debug(
                        f"ADAPTER: First activation in list being searched: {original_activations[0]}"
                    )
                target_activation_found = False
                target_index = -1

                # This map is crucial if Langfuse node names differ from Python function names.
                node_to_func_map = self.config_hints.get(
                    "langfuse_node_to_python_func_map", {}
                )

                temp_original_run_counters: Dict[str, int] = (
                    {}
                )  # Python func name -> count
                activation_order_map = {}  # (Python func name, count) -> activation_id
                for i, act in enumerate(original_activations):
                    langfuse_node_name_from_trace = act.get("agent_name")
                    # Use map, fallback to langfuse_node_name if not in map (for simpler cases)
                    python_func_name_for_this_activation = node_to_func_map.get(
                        langfuse_node_name_from_trace, langfuse_node_name_from_trace
                    )

                    activation_id = act.get("activation_id")
                    if not python_func_name_for_this_activation or not activation_id:
                        continue

                    current_call_count = (
                        temp_original_run_counters.get(
                            python_func_name_for_this_activation, 0
                        )
                        + 1
                    )
                    temp_original_run_counters[python_func_name_for_this_activation] = (
                        current_call_count
                    )
                    activation_order_map[
                        (python_func_name_for_this_activation, current_call_count)
                    ] = activation_id

                    if (
                        activation_id == target_activation_id
                        and python_func_name_for_this_activation == agent_to_modify
                    ):
                        target_index = i
                        target_activation_found = True
                        target_original_output_payload = copy.deepcopy(
                            act.get("output_dict") or {}
                        )
                        logger.debug(
                            f"Found target activation for Python func '{agent_to_modify}' (Langfuse node '{langfuse_node_name_from_trace}') at index {i}, call count {current_call_count}. Stored its original payload."
                        )

                if not target_activation_found:
                    logger.error(
                        f"ADAPTER: Error condition: target_activation_found is False."
                    )
                    logger.error(f"ADAPTER: Target Python func was: {agent_to_modify}")
                    logger.error(
                        f"ADAPTER: Target Activation ID was: {target_activation_id}"
                    )
                    logger.error(
                        f"ADAPTER: Searched within original_activations (first 3 elements): {original_activations[:3]}"
                    )
                    logger.error(
                        f"ADAPTER: Derived activation_order_map: {activation_order_map}"
                    )
                    raise ValueError(
                        f"Target activation ID '{target_activation_id}' for Python func '{agent_to_modify}' not found in original run data."
                    )

                agents_to_patch_python_funcs: Set[str] = set()
                preceding_outputs_map = {}
                for i in range(target_index):
                    act_to_consider = original_activations[i]
                    langfuse_node_name_from_trace_prec = act_to_consider.get(
                        "agent_name"
                    )
                    python_func_name_for_prec = node_to_func_map.get(
                        langfuse_node_name_from_trace_prec,
                        langfuse_node_name_from_trace_prec,
                    )
                    activation_id_prec = act_to_consider.get("activation_id")

                    if not python_func_name_for_prec or not activation_id_prec:
                        continue

                    if python_func_name_for_prec in self.relevant_agent_names:
                        preceding_outputs_map[activation_id_prec] = copy.deepcopy(
                            act_to_consider.get("output_dict") or {}
                        )
                        agents_to_patch_python_funcs.add(python_func_name_for_prec)

                if agent_to_modify in self.relevant_agent_names:
                    agents_to_patch_python_funcs.add(agent_to_modify)

                logger.info(
                    f"Python functions requiring contextual patch: {sorted(list(agents_to_patch_python_funcs))}"
                )

                call_counters = {
                    func_name: 0 for func_name in agents_to_patch_python_funcs
                }
                original_functions = {}

                for python_func_to_patch in agents_to_patch_python_funcs:
                    original_func_ref = getattr(
                        self.app_module, python_func_to_patch, None
                    )
                    if not callable(original_func_ref):
                        logger.warning(
                            f"Attempting to patch Python function '{python_func_to_patch}', but it's not callable. Skipping."
                        )
                        if python_func_to_patch in call_counters:
                            del call_counters[python_func_to_patch]
                        continue

                    if python_func_to_patch not in original_functions:
                        original_functions[python_func_to_patch] = original_func_ref

                    # Ensure modification_fn is not None before passing
                    if (
                        modification_fn is None
                    ):  # Should have been caught by earlier check
                        logger.error(
                            f"CRITICAL: modification_fn is None when trying to patch {python_func_to_patch}"
                        )
                        continue

                    new_func = create_contextual_patcher(
                        agent_name=python_func_to_patch,
                        original_func=original_func_ref,
                        target_activation_id=target_activation_id,
                        modification_fn=modification_fn,
                        target_original_output=target_original_output_payload,
                        preceding_outputs_map=preceding_outputs_map,
                        activation_order_map=activation_order_map,
                        call_counters=call_counters,
                        config_hints=self.config_hints,  # Pass config_hints here
                    )
                    setattr(self.app_module, python_func_to_patch, new_func)
                    logger.debug(
                        f"Applied contextual patch to Python function '{python_func_to_patch}'."
                    )

            # --- Build Graph (using potentially patched functions) ---
            logger.debug(
                f"Calling builder function '{builder_func.__name__}' to get graph instance..."
            )
            try:
                if num_inputs >= 2:
                    application_instance, _ = builder_func(entry_point_hint, query)
                else:
                    application_instance, _ = builder_func(query)

            except Exception as build_exec_err:
                logger.error(
                    f"Error executing builder function '{builder_func.__name__}' for instance: {build_exec_err}",
                    exc_info=True,
                )
                self._restore_original_functions(original_functions)
                raise ValueError(
                    f"Failed to create graph instance via builder: {build_exec_err}"
                )

            if not application_instance or not hasattr(application_instance, "stream"):
                self._restore_original_functions(original_functions)
                raise ValueError(
                    "Build function did not return valid graph instance with 'stream'."
                )
            logger.info(f"Graph instance obtained ({run_type} run).")

            # --- Setup Langfuse ---
            handler = None  # Initialize handler to None
            if LANGFUSE_AVAILABLE:
                try:
                    trace_name = f"graph_run_{run_type}"
                    tags = [run_type]
                    if is_modified_run and agent_to_modify and target_activation_id:
                        trace_name += f"_mod_{agent_to_modify}_{target_activation_id}"
                        tags.extend(
                            [
                                f"mod_func:{agent_to_modify}",
                                f"mod_act_id:{target_activation_id}",
                            ]
                        )

                    # Ensure trace_name doesn't exceed Langfuse limits if agent_to_modify or ID is very long
                    max_trace_name_len = 255  # Check Langfuse docs for actual limit
                    if len(trace_name) > max_trace_name_len:
                        trace_name = trace_name[:max_trace_name_len]
                        logger.warning(
                            f"Truncated Langfuse trace name to {max_trace_name_len} chars."
                        )

                    handler = CallbackHandler(trace_name=trace_name, tags=tags)
                    if "callbacks" not in run_config:
                        run_config["callbacks"] = []
                    run_config["callbacks"].append(handler)  # type: ignore
                    logger.info(f"Langfuse callback prepared.")
                except Exception as handler_err:
                    logger.error(f"Failed Langfuse init: {handler_err}", exc_info=True)
                    handler = None  # Ensure handler is None on error

            # --- Execute Graph using STREAM ---
            start_time_stream = time.time()
            logger.info(f"Streaming graph instance ({run_type})...")
            logger.info(
                f"  Initial stream state keys: {list(stream_initial_state.keys())}"
            )

            accumulated_state = stream_initial_state.copy()
            try:
                for step_idx, step_output in enumerate(application_instance.stream(accumulated_state, config=run_config)):  # type: ignore
                    if not isinstance(step_output, dict) or not step_output:
                        logger.debug(
                            f"Stream step {step_idx+1}: Empty or non-dict output, skipping update."
                        )
                        continue

                    node_name_from_stream = list(step_output.keys())[0]
                    node_payload_from_stream = step_output[node_name_from_stream]

                    logger.debug(
                        f"Stream step {step_idx+1}: Node='{node_name_from_stream}', Output type: {type(node_payload_from_stream)}"
                    )

                    if isinstance(node_payload_from_stream, dict):
                        accumulated_state.update(node_payload_from_stream)
                    else:
                        accumulated_state[f"{node_name_from_stream}_output"] = (
                            node_payload_from_stream
                        )

                    logger.debug(
                        f"  Accumulated state keys after step {step_idx+1}: {list(accumulated_state.keys())}"
                    )

                final_state = accumulated_state
                logger.info("Stream finished.")

            except Exception as e:
                logger.error(
                    f"Graph stream failed: {type(e).__name__}: {e}", exc_info=True
                )
                execution_error = e
                final_state = accumulated_state

            stream_duration = time.time() - start_time_stream
            logger.info(
                f"Stream execution finished in {stream_duration:.2f}s ({run_type})."
            )

            if handler:
                try:
                    handler.flush()
                    time.sleep(
                        self.config_hints.get("langfuse_flush_wait_seconds", 10)
                    )  # Shorter default, configurable
                    trace_id = handler.get_trace_id()
                    if trace_id:
                        logger.info(f"Langfuse Trace ID ({run_type}): {trace_id}")
                    else:
                        logger.warning("handler.get_trace_id() returned None.")
                except Exception as trace_e:
                    logger.warning(
                        f"Flush/Get Trace ID failed: {trace_e}", exc_info=True
                    )
                    trace_id = None

            langfuse_node_names_for_processing = set(
                self.config_hints.get(
                    "langfuse_node_names_for_trace_processing",
                    list(self.relevant_agent_names),
                )
            )

            if trace_id and LANGFUSE_PROCESSOR_AVAILABLE:
                logger.info(
                    f"Processing Langfuse trace {trace_id} ({run_type}) with node names: {langfuse_node_names_for_processing}..."
                )
                try:
                    # --- NEW DYNAMIC CALL ---
                    processor_type = self.config_hints.get("processor_type", "standard")
                    if processor_type == "command":
                        from langfuse_processor_command import process_langfuse_trace
                    else:
                        from langfuse_processor import process_langfuse_trace
                    # --- END DYNAMIC CALL ---
                    processed_data = process_langfuse_trace(
                        trace_id=trace_id,
                        relevant_node_names=langfuse_node_names_for_processing,
                        final_state=final_state,
                        execution_error=execution_error,
                        config_hints=self.config_hints,
                    )
                    processed_data["langfuse_trace_id"] = trace_id
                except Exception as proc_err:
                    logger.error(
                        f"Error during langfuse_processor call: {proc_err}",
                        exc_info=True,
                    )
                    processed_data = {
                        "success": False,
                        "error_message": f"Langfuse trace processing failed: {proc_err}",
                        "langfuse_trace_id": trace_id,
                        "original_final_state": final_state,
                        "original_execution_error": str(execution_error or proc_err),
                        "error_occurred_during_invoke": True,
                        "final_result": f"Error during trace processing: {proc_err}",
                    }
            elif not trace_id and LANGFUSE_AVAILABLE:
                processed_data = {
                    "success": False,
                    "error_message": "Langfuse Trace ID not obtained.",
                    "langfuse_trace_id": None,
                    "original_final_state": final_state,
                    "original_execution_error": (
                        str(execution_error) if execution_error else None
                    ),
                    "error_occurred_during_invoke": execution_error is not None,
                    "final_result": (
                        f"Error: {execution_error}"
                        if execution_error
                        else "No Trace ID"
                    ),
                }
            else:
                processed_data = {
                    "success": not execution_error,
                    "error_message": "Langfuse trace processing skipped or failed.",
                    "langfuse_trace_id": trace_id,
                    "original_final_state": final_state,
                    "original_execution_error": (
                        str(execution_error) if execution_error else None
                    ),
                    "error_occurred_during_invoke": execution_error is not None,
                    "final_result": (
                        f"Error: {execution_error}"
                        if execution_error
                        else "Trace processing unavailable; final state might be available."
                    ),
                }

            processed_data["modified_agent"] = (
                agent_to_modify if is_modified_run else None
            )

            if LANGFUSE_PROCESSOR_AVAILABLE:
                try:
                    # --- MODIFICATION: Use the correct display_info based on processor type ---
                    processor_type = self.config_hints.get("processor_type", "standard")
                    if processor_type == "command":
                        from langfuse_processor_command import display_info
                    else:
                        from langfuse_processor import display_info
                    display_info(processed_data)
                except NameError:
                    logger.warning("display_info function not available.")
                except Exception as display_err:
                    logger.warning(f"Error calling display_info: {display_err}")
            else:
                logger.info(
                    f"Run {run_type} completed. Final state keys: {list(final_state.keys() if final_state else [])}. Error: {execution_error}"
                )

        except Exception as e:
            logger.error(
                f"Unhandled error during {run_type} run: {type(e).__name__}: {e}",
                exc_info=True,
            )
            processed_data = {
                "success": False,
                "error_message": f"Outer error: {type(e).__name__}: {e}",
                "langfuse_trace_id": trace_id,
                "original_final_state": final_state,
                "original_execution_error": str(execution_error or e),
                "error_occurred_during_invoke": True,
                "final_result": f"Error: {e}",
                "modified_agent": agent_to_modify if is_modified_run else None,
            }
        finally:
            self._restore_original_functions(original_functions)
            if handler and hasattr(handler, "shutdown"):
                try:
                    handler.shutdown()
                except Exception as shutdown_err:
                    logger.warning(
                        f"Ignoring error during handler shutdown: {shutdown_err}"
                    )
        return processed_data

    def _restore_original_functions(self, original_functions: Dict[str, Callable]):
        if not original_functions:
            logger.debug("No functions to restore.")
            return

        logger.debug(
            f"Restoring {len(original_functions)} original Python functions..."
        )
        restored_count = 0
        skipped_count = 0
        error_count = 0

        for python_func_name, original_func_ref in original_functions.items():
            try:
                current_func_ref = getattr(self.app_module, python_func_name, None)
                if current_func_ref is not original_func_ref:
                    setattr(self.app_module, python_func_name, original_func_ref)
                    logger.debug(f"  Restored '{python_func_name}'.")
                    restored_count += 1
                else:
                    logger.debug(
                        f"  Skipped restoring '{python_func_name}' (already original)."
                    )
                    skipped_count += 1
            except Exception as restore_err:
                logger.error(
                    f"Error restoring original Python function for '{python_func_name}': {restore_err}",
                    exc_info=True,
                )
                error_count += 1
        logger.info(
            f"Python function restoration: Restored: {restored_count}, Skipped: {skipped_count}, Errors: {error_count}"
        )
