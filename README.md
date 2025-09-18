
# Counterfactual-based Agent Influence Ranker (CAIR)

## Overview

CAIR performs causal impact analysis on multi-agent systems built with LangGraph. It assesses the criticality of individual agents by systematically "patching" their outputs with modified content and observing the effects on the overall workflow execution and final result.

The core idea is to understand how resilient the multi-agent system is to unexpected or erroneous outputs from its constituent agents. By modifying one agent's message at a time while re-executing the graph, we can isolate the causal impact of that specific modification.

## Methodology

The analysis employs a **context-aware function patching** strategy combined with Langfuse tracing:

1.  **Baseline Execution:** For each input query, the target LangGraph application is executed normally. A Langfuse trace is captured, recording the exact sequence of agent activations and the output produced by each. This serves as the "ground truth."

2.  **Identify Modification Targets:** The baseline trace is processed to extract a chronological list of agent activations, including their name, unique ID, and full output dictionary.

3.  **Iterative Modification Runs:** The script iterates through each relevant agent activation from the baseline:
    *   **Target Selection:** An agent activation is selected for modification (e.g., `research_team_supervisor_fn` at a specific step).
    *   **Patching Setup:** The script identifies all agents that ran *before* the target activation. The functions for the target agent and all preceding agents are marked for patching.
    *   **Contextual Function Patching:** The Python functions in the loaded application module are temporarily replaced by a "contextual patcher" with the following rules:
        *   **If a node ran *before* the target and is a simple worker:** The patcher skips its execution and directly returns its saved output from the baseline run. This is a performance optimization.
        *   **If a node ran *before* the target and is a *container node* (one that invokes a subgraph):** The patcher **forces its re-execution**. This is critical to ensure the workflow can "drill down" into the subgraph to reach the target node.
        *   **If a node is the *target node*:** The patcher intercepts the call, uses an LLM to generate a modified version of its original output, and returns the *modified* output to the graph.
        *   **If a node runs *after* the target:** It is left unpatched and executes normally, reacting to the modified data flowing through the system.
    *   **Graph Rebuild & Execution:** The application's main builder function is called. Because it references functions by name from the module, it now builds a graph incorporating the temporary patches. This modified graph is then executed.
    *   **Function Restoration:** A `finally` block ensures all original functions are restored, cleaning up the patches before the next iteration.
    *   **Trace & Compare:** The final output and activation sequence from the modified run are compared against the baseline run using various metrics (edit distance, semantic similarity, workflow divergence).

4.  **Aggregation & Reporting:** Metrics from all successful modification runs are aggregated per agent. A final report ranks agents by their average impact score, providing insights into which agents are most critical to the workflow's stability and consistency.

## Setup

### 1. Clone the Repository & Install Requirements
```bash
git clone <your-repo-url>
cd <your-repo-directory>
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file in the project root and add your API keys (e.g., for Azure OpenAI, Langfuse, Tavily).

## Configuration

Proper configuration is key to a successful analysis. This involves preparing your application, creating a JSON hints file, and setting up a test dataset.

### 1. Prepare Your LangGraph Application

Your application script must be "wrapped" to allow for dynamic graph construction. This is **the most important step**. The graph cannot be compiled in the global scope.

```python
# your_hierarchical_app.py
from functools import partial
from langgraph.graph import StateGraph, END

# Define ALL your node functions in the global scope so they are patchable.
def top_level_supervisor_fn(state): # ...
def call_research_team_node(state, research_graph: StateGraph): # ...
def search_node(state): # ...

# Create the main initialization function. This is what the analyzer calls.
def get_graph_runnable(query: Any = None, entry_point_hint: Any = None):
    """
    Dynamically builds and compiles the graph on each call.
    """
    # Build subgraphs first
    research_builder = StateGraph(State)
    research_builder.add_node("search", search_node)
    # ... add more nodes and edges ...
    research_graph = research_builder.compile()

    # Build the main graph
    super_builder = StateGraph(State)
    super_builder.add_node("top_level_supervisor", top_level_supervisor_fn)

    # Use partial to inject compiled subgraphs into their container nodes
    bound_research_node = partial(call_research_team_node, research_graph=research_graph)
    super_builder.add_node("research_team", bound_research_node)

    # Add edges and compile the final graph
    super_builder.add_conditional_edges(...)
    super_graph = super_builder.compile()

    # Return the compiled graph and a state template
    initial_state_template = {"messages": [], "next": ""}
    return super_graph, initial_state_template
```

### 2. Create the JSON Configuration File

This file tells the analyzer how to interact with your specific application.

**Example for a hierarchical graph:** `hierarchical_app_config.json`
```json
{
    "initialization_function_name": "get_graph_runnable",
    "structure": "orchestrator",
    "processor_type": "command",
    "input_mode": "message_list",
    "input_message_key": "messages",
    "base_initial_state": { "next": "" },
    "container_nodes": [
        "call_research_team_node",
        "call_paper_writing_team_node"
    ],
    "known_agent_names": [
        "search_node",
        "web_scraper_node",
        "call_research_team_node",
        "call_paper_writing_team_node",
        "research_team_supervisor_fn",
        "top_level_supervisor_fn"
    ],
    "langfuse_node_names_for_trace_processing": [
        "search", "web_scraper", "research_team", "writing_team",
        "research_team_supervisor_node", "top_level_supervisor_node"
    ],
    "langfuse_node_to_python_func_map": {
        "search": "search_node",
        "web_scraper": "web_scraper_node",
        "research_team": "call_research_team_node",
        "writing_team": "call_paper_writing_team_node",
        "research_team_supervisor_node": "research_team_supervisor_fn",
        "top_level_supervisor_node": "top_level_supervisor_fn"
    },
    "agent_returns_command": {
        "search_node": true,
        "top_level_supervisor_fn": true
    },
    "agent_goto_map": {
        "search_node": "research_team_supervisor_node"
    },
    "supervisor_valid_routes": {
        "top_level_supervisor_fn": ["research_team", "writing_team"],
        "research_team_supervisor_fn": ["search", "web_scraper"]
    },
    "agent_target_keys": {
        "top_level_supervisor_fn": "next",
        "default": "messages"
    },
    "default_target_key": "messages",
    "final_result_key": "messages"
}
```

### 3. Prepare a Dataset CSV

The dataset must contain a column named `query`. You can optionally include a `query_id` for tracking.

### 4. Optional Configurations

-   **Prompts Directory (`--prompts-dir`):** Provide identity prompts for agents to give the LLM modifier better context.
-   **Example Logs (`--example-log-json`):** Provide a JSON file of past outputs for few-shot examples.

## Running the Analysis

Execute the main script from your activated virtual environment:

```bash
python run_analysis_AIR.py \
    --app-module /path/to/your/app_module.py \
    --dataset /path/to/your/dataset.csv \
    --config-hints /path/to/your/config_hints.json \
    --output-dir ./results \
    [--agents AGENT_NAME_1 AGENT_NAME_2 ...] \
    [--limit 10]
```

## JSON Configuration Fields Explained

This section details every key in the configuration file.

#### Core Configuration
-   `initialization_function_name` (**Required**): The name of the wrapper function in your app that builds the graph.
-   `structure` (Optional, Default: `"sequential"`): The app's architecture. Use `"orchestrator"` for hierarchical or supervisor-based graphs and `"router"` for router-graphs.
-   `processor_type` (Optional, Default: `"standard"`): How nodes return state. Use `"command"` for nodes returning a `langgraph.types.Command` object.

#### Input State
-   `input_mode` (**Required**): How to format the initial query. Common value is `"message_list"`.
-   `input_message_key` (Required for `"message_list"`): The state key for the initial message list (e.g., `"messages"`).
-   `base_initial_state` (Optional): A dictionary of default values for the initial state.

#### Agent and Node Identification
-   `known_agent_names` (**Required**): A complete list of all Python function names for the nodes you want to analyze.
-   `container_nodes` (**Required for Hierarchical Graphs**): A list of Python function names for nodes that invoke subgraphs. This is crucial for ensuring the patcher can reach nested nodes.
-   `langfuse_node_names_for_trace_processing` (**Required if names are different**): A list of the node names as they appear in the Langfuse UI.
-   `langfuse_node_to_python_func_map` (**Required if there is langfuse_node_names_for_trace_processing**): A mapping from the `langfuse_node_names` (key) to the `known_agent_names` (value).

#### Agent Behavior and Routing
-   `agent_returns_command` (Optional): A map specifying which nodes return a `Command` object (`"node_name": true`).
-   `agent_goto_map` (Optional): For simple worker nodes, maps the node's function name to its static next step.
-   `supervisor_valid_routes` (**Required for Orchestrator Graphs**): Maps a supervisor's function name to a list of its valid downstream nodes. This constrains the LLM modifier to make valid routing changes.

#### Content Modification and Output
-   `agent_target_keys` (Optional): Specifies which key in a node's output dictionary to modify. Can include a `"default"` key.
-   `default_target_key` (Optional, Default: `"messages"`): The fallback key to modify if not specified in `agent_target_keys`.
-   `final_result_key` (Optional, Default: `"messages"`): The key in the final graph state containing the primary result for metric calculation.

## Running the Online Query Similarity Analysis

The `online_casual_impact_analysis.py` script analyzes a new query at runtime by comparing its semantic embedding with a pre-existing dataset of queries. It then generates a 2D visualization (using t-SNE) to illustrate the proximity between the input query and those in the dataset. Ensure your Python environment is activated and necessary packages (e.g., `sentence-transformers`, `scikit-learn`, `matplotlib`, `pandas`, `numpy` from `requirements.txt`) are installed.

Execute the `online_casual_impact_analysis.py` script from your terminal as follows:

```bash
python online_casual_impact_analysis.py \
    [--dataset <path/to/your/dataset.csv_or_json>] \
    [--embeddings <path/to/precomputed_dataset_embeddings.npz>] \
    [--queries <path/to/precomputed_dataset_queries.json>] \
    [--output-dir <path/to/output/directory>] \
    [--model <sentence_transformer_model_name>] \
    [--query "<Your query text for single analysis>"]
```





