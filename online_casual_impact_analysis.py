#!/usr/bin/env python
"""
Online Causal Impact Analysis Script

This script loads a query dataset, creates embeddings for all queries,
and given a new query at runtime, compares its embedding with the dataset
and generates a 2D visualization showing the proximity between queries.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sentence_transformers import SentenceTransformer
import argparse
from datetime import datetime
from typing import Dict, List, Any, Tuple, Optional
import csv


class QueryEmbeddingAnalyzer:
    """
    Analyzes query embeddings and visualizes their relationships.
    """

    def __init__(
        self,
        dataset_path: str = None,
        output_dir: str = "online_analysis_results",
        model_name: str = "all-MiniLM-L6-v2",
        random_state: int = 42,
    ):
        """
        Initialize the query embedding analyzer.

        Args:
            dataset_path: Path to CSV dataset containing queries
            output_dir: Directory to save results
            model_name: Name of the sentence transformer model to use
            random_state: Random seed for t-SNE
        """
        self.dataset_path = dataset_path
        self.output_dir = output_dir
        self.model_name = model_name
        self.random_state = random_state

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Load model
        print(f"Loading sentence transformer model: {model_name}")
        self.model = SentenceTransformer(model_name)

        # Initialize storage
        self.dataset_queries = {}  # {query_id: query_text}
        self.dataset_embeddings = {}  # {query_id: embedding}
        self.runtime_query = None
        self.runtime_embedding = None
        self.similarities = {}  # {query_id: similarity_score}

        # Load dataset if provided
        if dataset_path and os.path.exists(dataset_path):
            self.load_dataset(dataset_path)

    def load_dataset(self, dataset_path: str) -> None:
        """
        Load queries from a dataset file (CSV or JSON).

        Args:
            dataset_path: Path to the dataset file
        """
        print(f"Loading dataset from: {dataset_path}")

        if dataset_path.endswith(".csv"):
            try:
                # Try to load as CSV
                df = pd.read_csv(dataset_path)

                # Check for required columns
                if "query_id" in df.columns and "query" in df.columns:
                    for _, row in df.iterrows():
                        self.dataset_queries[str(row["query_id"])] = str(row["query"])
                else:
                    # Fallback to using first column as ID and second as query
                    df.columns = [
                        "query_id" if i == 0 else "query" if i == 1 else f"col_{i}"
                        for i, col in enumerate(df.columns)
                    ]
                    for _, row in df.iterrows():
                        self.dataset_queries[str(row["query_id"])] = str(row["query"])
            except Exception as e:
                print(f"Error loading CSV dataset: {e}")
                return

        elif dataset_path.endswith(".json"):
            try:
                # Try to load as JSON
                with open(dataset_path, "r") as f:
                    data = json.load(f)

                # Handle different JSON formats
                if isinstance(data, dict):
                    # Format: {query_id: query_text, ...}
                    self.dataset_queries = {str(k): str(v) for k, v in data.items()}
                elif isinstance(data, list):
                    # Format: [{query_id: id, query: text}, ...]
                    for item in data:
                        if "query_id" in item and "query" in item:
                            self.dataset_queries[str(item["query_id"])] = str(
                                item["query"]
                            )
                        elif "id" in item and "query" in item:
                            self.dataset_queries[str(item["id"])] = str(item["query"])
            except Exception as e:
                print(f"Error loading JSON dataset: {e}")
                return
        else:
            print(f"Unsupported file format: {dataset_path}")
            return

        print(f"Loaded {len(self.dataset_queries)} queries from dataset")

        # Generate embeddings for all dataset queries
        self.compute_dataset_embeddings()

    def compute_dataset_embeddings(self) -> None:
        """
        Compute embeddings for all queries in the dataset.
        """
        if not self.dataset_queries:
            print("No dataset queries to embed")
            return

        print(
            f"Computing embeddings for {len(self.dataset_queries)} dataset queries..."
        )

        queries = list(self.dataset_queries.values())
        query_ids = list(self.dataset_queries.keys())

        # Compute embeddings in batches
        embeddings = self.model.encode(queries, show_progress_bar=True)

        # Store embeddings
        for i, query_id in enumerate(query_ids):
            self.dataset_embeddings[query_id] = embeddings[i]

        print(f"Computed embeddings for {len(self.dataset_embeddings)} dataset queries")

        # Save embeddings to file
        self._save_embeddings()

    def _save_embeddings(self) -> None:
        """
        Save dataset embeddings to file.
        """
        # Create a numpy array of embeddings
        query_ids = list(self.dataset_embeddings.keys())
        embeddings = np.array([self.dataset_embeddings[qid] for qid in query_ids])

        # Save embeddings and query ids
        embeddings_file = os.path.join(self.output_dir, "dataset_embeddings.npz")
        np.savez(embeddings_file, embeddings=embeddings, query_ids=query_ids)

        # Save queries dictionary
        queries_file = os.path.join(self.output_dir, "dataset_queries.json")
        with open(queries_file, "w") as f:
            json.dump(self.dataset_queries, f, indent=2)

        print(f"Saved dataset embeddings to {embeddings_file}")
        print(f"Saved dataset queries to {queries_file}")

    def load_embeddings(self, embeddings_file: str, queries_file: str = None) -> None:
        """
        Load precomputed embeddings from file.

        Args:
            embeddings_file: Path to .npz file with embeddings
            queries_file: Path to .json file with query texts
        """
        try:
            # Load embeddings
            data = np.load(embeddings_file, allow_pickle=True)
            embeddings = data["embeddings"]
            query_ids = data["query_ids"]

            # Store embeddings
            self.dataset_embeddings = {
                str(query_ids[i]): embeddings[i] for i in range(len(query_ids))
            }

            print(
                f"Loaded {len(self.dataset_embeddings)} embeddings from {embeddings_file}"
            )

            # Load queries if provided
            if queries_file and os.path.exists(queries_file):
                with open(queries_file, "r") as f:
                    self.dataset_queries = json.load(f)
                print(f"Loaded {len(self.dataset_queries)} queries from {queries_file}")

        except Exception as e:
            print(f"Error loading embeddings: {e}")

    def compute_query_embedding(self, query: str) -> np.ndarray:
        """
        Compute embedding for a single query.

        Args:
            query: Query text

        Returns:
            Embedding vector
        """
        # Store the runtime query
        self.runtime_query = query

        # Compute embedding
        self.runtime_embedding = self.model.encode(query)

        return self.runtime_embedding

    def compute_similarities(self) -> Dict[str, float]:
        """
        Compute cosine similarities between runtime query and all dataset queries.

        Returns:
            Dictionary mapping query_ids to similarity scores
        """
        if self.runtime_embedding is None:
            print("No runtime query embedding available")
            return {}

        if not self.dataset_embeddings:
            print("No dataset embeddings available")
            return {}

        # Compute cosine similarities
        similarities = {}
        for query_id, embedding in self.dataset_embeddings.items():
            # Cosine similarity
            similarity = np.dot(self.runtime_embedding, embedding) / (
                np.linalg.norm(self.runtime_embedding) * np.linalg.norm(embedding)
            )
            similarities[query_id] = float(similarity)

        # Store similarities
        self.similarities = similarities

        # Sort by similarity (descending)
        sorted_similarities = {
            k: v
            for k, v in sorted(
                similarities.items(), key=lambda item: item[1], reverse=True
            )
        }

        return sorted_similarities

    def generate_visualization(self, output_file: str = None) -> str:
        """
        Generate 2D visualization of query embeddings using t-SNE.

        Args:
            output_file: Path to save the visualization (if None, auto-generated)

        Returns:
            Path to the generated visualization file
        """
        if self.runtime_embedding is None:
            print("No runtime query embedding available")
            return None

        if not self.dataset_embeddings:
            print("No dataset embeddings available")
            return None

        # Prepare embeddings for t-SNE
        query_ids = list(self.dataset_embeddings.keys())
        embeddings = [self.dataset_embeddings[qid] for qid in query_ids]

        # Add runtime query embedding
        all_embeddings = np.vstack([embeddings, self.runtime_embedding])

        # Apply t-SNE dimensionality reduction
        print("Applying t-SNE dimensionality reduction...")
        tsne = TSNE(
            n_components=2,
            random_state=self.random_state,
            perplexity=min(30, len(all_embeddings) - 1),
        )
        reduced_embeddings = tsne.fit_transform(all_embeddings)

        # Extract coordinates
        dataset_points = reduced_embeddings[:-1]
        runtime_point = reduced_embeddings[-1]

        # Generate plot
        plt.figure(figsize=(10, 8))

        # Plot dataset points
        plt.scatter(
            dataset_points[:, 0],
            dataset_points[:, 1],
            c="red",
            marker="o",
            alpha=0.7,
            label="Dataset Queries",
        )

        # Plot runtime query point
        plt.scatter(
            runtime_point[0],
            runtime_point[1],
            c="green",
            marker="o",
            s=100,
            label="Input Query",
        )

        # Add labels for dataset points
        for i, qid in enumerate(query_ids):
            plt.annotate(
                qid,
                (dataset_points[i, 0], dataset_points[i, 1]),
                textcoords="offset points",
                xytext=(0, 5),
                ha="center",
            )

        # Add label for runtime query
        plt.annotate(
            "Input query",
            (runtime_point[0], runtime_point[1]),
            textcoords="offset points",
            xytext=(0, -15),
            ha="center",
        )

        # Draw arrow from runtime query to the most similar query only
        if self.similarities:
            # Get the most similar query
            top_query = sorted(
                self.similarities.items(), key=lambda x: x[1], reverse=True
            )[0]

            # Get query ID and similarity
            qid, similarity = top_query

            # Find index of query
            idx = query_ids.index(qid)

            # Draw arrow
            plt.arrow(
                runtime_point[0],
                runtime_point[1],
                dataset_points[idx, 0] - runtime_point[0],
                dataset_points[idx, 1] - runtime_point[1],
                head_width=0.2,
                head_length=0.3,
                fc="black",
                ec="black",
                length_includes_head=True,
            )

        plt.title("Query Embeddings Visualization")
        plt.legend()
        plt.grid(True)

        # Save plot
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(
                self.output_dir, f"query_visualization_{timestamp}.png"
            )

        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"Saved visualization to {output_file}")

        # Show plot
        plt.tight_layout()
        plt.show()

        return output_file

    def analyze_query(self, query: str, generate_plot: bool = True) -> Dict[str, Any]:
        """
        Analyze a query by comparing it with dataset queries.

        Args:
            query: Query to analyze
            generate_plot: Whether to generate visualization

        Returns:
            Dictionary with analysis results
        """
        # Compute query embedding
        embedding = self.compute_query_embedding(query)

        # Compute similarities with dataset queries
        similarities = self.compute_similarities()

        # Generate visualization if requested
        viz_path = None
        if generate_plot:
            viz_path = self.generate_visualization()

        # Prepare results
        results = {
            "query": query,
            "embedding_shape": embedding.shape,
            "top_similar_queries": {
                qid: {
                    "similarity": score,
                    "query": self.dataset_queries.get(qid, "Unknown query"),
                }
                for qid, score in list(similarities.items())[:10]  # Top 10 similar
            },
            "visualization_path": viz_path,
        }

        return results


def main():
    """Main function for command-line use."""
    parser = argparse.ArgumentParser(
        description="Analyze query embeddings and visualize relationships"
    )
    parser.add_argument(
        "--dataset", help="Path to dataset file (CSV or JSON)", default=None
    )
    parser.add_argument(
        "--embeddings", help="Path to precomputed embeddings file (.npz)", default=None
    )
    parser.add_argument(
        "--queries",
        help="Path to queries file (.json) when using precomputed embeddings",
        default=None,
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to save results",
        default="online_analysis_results",
    )
    parser.add_argument(
        "--model",
        help="Name of the sentence transformer model to use",
        default="all-MiniLM-L6-v2",
    )
    parser.add_argument("--query", help="Query to analyze", default=None)

    args = parser.parse_args()

    # Create analyzer
    analyzer = QueryEmbeddingAnalyzer(
        dataset_path=args.dataset, output_dir=args.output_dir, model_name=args.model
    )

    # Load precomputed embeddings if provided
    if args.embeddings:
        analyzer.load_embeddings(args.embeddings, args.queries)

    # Process query if provided
    if args.query:
        results = analyzer.analyze_query(args.query)
        print("\nAnalysis Results:")
        print(f"Query: {results['query']}")
        print("\nTop Similar Queries:")
        for qid, data in results["top_similar_queries"].items():
            print(f"{qid}: {data['similarity']:.4f} - {data['query'][:50]}...")
        print(f"\nVisualization saved to: {results['visualization_path']}")
    else:
        # Interactive mode
        print("\nEnter a query to analyze (or 'quit' to exit):")
        while True:
            query = input("> ")
            if query.lower() in ["quit", "exit", "q"]:
                break

            if query:
                results = analyzer.analyze_query(query)
                print("\nTop Similar Queries:")
                for qid, data in results["top_similar_queries"].items():
                    print(f"{qid}: {data['similarity']:.4f} - {data['query'][:50]}...")


if __name__ == "__main__":
    main()
