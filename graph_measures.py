# --- START OF FILE graph_measures.py ---

#!/usr/bin/env python
"""
Graph Centrality Calculator

This script calculates various centrality measures for a graph
and saves the results to a JSON file.
"""
import networkx as nx
import json
import os
import argparse
from typing import Dict, Any, Optional


# --- calculate_centrality_measures (Unchanged) ---
def calculate_centrality_measures(graph: nx.Graph) -> Dict[str, Dict[str, float]]:
    """
    Calculate centrality measures for a graph.

    Args:
        graph: NetworkX graph object

    Returns:
        Dictionary containing centrality measures for each node
    """
    centrality_measures = {"betweenness_centrality": {}, "eigenvector_centrality": {}}
    try:
        betweenness = nx.betweenness_centrality(graph)
        centrality_measures["betweenness_centrality"] = betweenness
    except Exception as e:
        print(f"Error calculating betweenness centrality: {str(e)}")
        centrality_measures["betweenness_centrality"] = {"error": str(e)}
    try:
        # Increase max_iter for potentially better convergence, handle potential errors
        eigenvector = nx.eigenvector_centrality(
            graph, max_iter=1000, tol=1e-06, nstart=None, weight=None
        )
        centrality_measures["eigenvector_centrality"] = eigenvector
    except nx.PowerIterationFailedConvergence as e:
        print(
            f"Eigenvector centrality did not converge: {str(e)}. Result may be inaccurate."
        )
        # Optionally return partial results or handle differently
        centrality_measures["eigenvector_centrality"] = {
            "error": f"Convergence error: {str(e)}"
        }
    except Exception as e:
        print(f"Error calculating eigenvector centrality: {str(e)}")
        centrality_measures["eigenvector_centrality"] = {"error": str(e)}
    return centrality_measures


# --- save_centrality_measures (Unchanged) ---
def save_centrality_measures(
    centrality_measures: Dict[str, Dict[str, float]], output_file: str
) -> None:
    """
    Save centrality measures to a JSON file. Ensures directory exists.

    Args:
        centrality_measures: Dictionary containing centrality measures
        output_file: Path to output JSON file
    """
    try:
        # Create directory if it doesn't exist
        output_dir = os.path.dirname(os.path.abspath(output_file))
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
            print(f"Created directory: {output_dir}")

        # Save to JSON file
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(centrality_measures, f, indent=2)

        print(f"Centrality measures saved to {output_file}")
    except Exception as e:
        print(f"Error saving centrality measures to {output_file}: {e}")


# --- calculate_and_save_centrality (MODIFIED) ---
def calculate_and_save_centrality(
    graph: nx.Graph,
    output_file: str = "graph_measure.json",  # Default filename updated
    exclude_nodes: Optional[list] = None,  # Optional list of nodes to exclude
) -> Dict[str, Dict[str, float]]:
    """
    Calculate centrality measures, exclude specified nodes, and save results.

    Args:
        graph: NetworkX graph object
        output_file: Path to output JSON file
        exclude_nodes: List of node names to exclude from the final output.

    Returns:
        Dictionary containing filtered centrality measures
    """
    # Calculate centrality measures
    centrality_measures = calculate_centrality_measures(graph)

    # --- ADDED: Exclude nodes ---
    if exclude_nodes:
        print(f"Excluding nodes from output: {exclude_nodes}")
        filtered_measures = {}
        for measure_type, node_scores in centrality_measures.items():
            # Check if it's a dict of scores (and not an error message)
            if isinstance(node_scores, dict):
                # Create a new dict excluding the specified nodes
                filtered_scores = {
                    node: score
                    for node, score in node_scores.items()
                    if node not in exclude_nodes
                }
                filtered_measures[measure_type] = filtered_scores
            else:
                # Keep error messages or other non-dict values as is
                filtered_measures[measure_type] = node_scores
        centrality_measures = filtered_measures  # Replace with filtered results
    # --- END ADDED ---

    # Save results to JSON file
    save_centrality_measures(centrality_measures, output_file)

    return centrality_measures


# --- main (MODIFIED for exclude_nodes) ---
def main():
    """Main function to handle command-line usage"""
    parser = argparse.ArgumentParser(
        description="Calculate centrality measures for a graph"
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to input graph file (NetworkX supported formats)",
    )
    # Keep output-file here for standalone use, default name changed
    parser.add_argument(
        "--output-file",
        default="graph_measure.json",
        help="Path to output JSON file",
    )
    parser.add_argument(
        "--format",
        default="graphml",
        help="Format of input graph file (graphml, gml, edgelist, etc.)",
    )
    # Add argument to exclude nodes
    parser.add_argument(
        "--exclude-nodes",
        nargs="*",  # 0 or more arguments
        default=["__start__"],  # Default to excluding __start__
        help="Space-separated list of node names to exclude from the output JSON.",
    )
    args = parser.parse_args()

    try:
        if args.format == "graphml":
            graph = nx.read_graphml(args.input_file)
        elif args.format == "gml":
            graph = nx.read_gml(args.input_file)
        elif args.format == "edgelist":
            # Assuming simple edgelist, might need more options for delimiters/data
            graph = nx.read_edgelist(
                args.input_file, create_using=nx.DiGraph()
            )  # Use DiGraph if directed
        else:
            print(f"Unsupported format: {args.format}")
            return

        # Pass the exclude_nodes list
        calculate_and_save_centrality(graph, args.output_file, args.exclude_nodes)
    except FileNotFoundError:
        print(f"Error: Input graph file not found at {args.input_file}")
    except Exception as e:
        print(f"Error loading graph or calculating centrality: {str(e)}")


if __name__ == "__main__":
    main()
# --- END OF FILE graph_measures.py ---
