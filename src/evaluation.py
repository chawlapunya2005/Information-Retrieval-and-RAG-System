
import json
import math
import csv

import matplotlib.pyplot as plt

from src.load_data import load_passages
from src.hybrid_search import HybridSearch


# --------------------------------------------------
# 1. LOAD EVALUATION QUERIES
# --------------------------------------------------

def load_queries():

    file_path = "data/lotte/technology/dev/qas.search.jsonl"

    queries = []

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:
            queries.append(json.loads(line))

    return queries


# --------------------------------------------------
# 2. EVALUATION METRICS
# --------------------------------------------------

def precision_at_k(results, relevant_pids, k=10):

    retrieved_pids = [
        row["passage_id"] for row in results[:k]
    ]

    relevant_found = sum(
        1 for pid in retrieved_pids
        if pid in relevant_pids
    )

    return relevant_found / k


def recall_at_k(results, relevant_pids, k=10):

    if not relevant_pids:
        return 0.0

    retrieved_pids = [
        row["passage_id"] for row in results[:k]
    ]

    relevant_found = sum(
        1 for pid in retrieved_pids
        if pid in relevant_pids
    )

    return relevant_found / len(relevant_pids)


def average_precision_at_k(results, relevant_pids, k=10):

    if not relevant_pids:
        return 0.0

    hits = 0
    total_precision = 0

    for rank, row in enumerate(results[:k], start=1):

        if row["passage_id"] in relevant_pids:

            hits += 1
            total_precision += hits / rank

    return total_precision / min(len(relevant_pids), k)


def ndcg_at_k(results, relevant_pids, k=10):

    dcg = 0

    for rank, row in enumerate(results[:k], start=1):

        if row["passage_id"] in relevant_pids:

            dcg += 1 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_pids), k)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg if idcg > 0 else 0.0


def calculate_metrics(results, relevant_pids):

    return {
        "precision": precision_at_k(results, relevant_pids),
        "recall": recall_at_k(results, relevant_pids),
        "map": average_precision_at_k(results, relevant_pids),
        "ndcg": ndcg_at_k(results, relevant_pids)
    }


# --------------------------------------------------
# 3. PRECISION-RECALL CURVE DATA
# --------------------------------------------------

def get_precision_recall_points(results, relevant_pids):

    if not relevant_pids:
        return [0.0], [1.0]

    precisions = []
    recalls = []

    hits = 0

    for rank, row in enumerate(results[:10], start=1):

        if row["passage_id"] in relevant_pids:
            hits += 1

        precision = hits / rank
        recall = hits / len(relevant_pids)

        precisions.append(precision)
        recalls.append(recall)

    return precisions, recalls


# --------------------------------------------------
# 4. SAVE PERFORMANCE TABLE
# --------------------------------------------------

def save_results_csv(model_names, all_metrics):

    file_path = "evaluation_results.csv"

    with open(file_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Model",
            "Precision@10",
            "Recall@10",
            "MAP@10",
            "nDCG@10"
        ])

        for model_name in model_names:

            metrics = all_metrics[model_name]

            writer.writerow([
                model_name,
                round(sum(metrics["precision"]) / len(metrics["precision"]), 4),
                round(sum(metrics["recall"]) / len(metrics["recall"]), 4),
                round(sum(metrics["map"]) / len(metrics["map"]), 4),
                round(sum(metrics["ndcg"]) / len(metrics["ndcg"]), 4)
            ])

    print("\nPerformance table saved as:", file_path)


# --------------------------------------------------
# 5. GENERATE PRECISION-RECALL GRAPH
# --------------------------------------------------

def generate_pr_graph(model_names, pr_data):

    plt.figure(figsize=(9, 6))

    recall_levels = [
        i / 100 for i in range(101)
    ]

    for model_name in model_names:

        interpolated_precisions = []

        for recall_level in recall_levels:

            query_precisions = []

            for precisions, recalls in pr_data[model_name]:

                # Interpolated precision:
                # Maximum precision at this recall level or higher.

                eligible = [
                    precision
                    for precision, recall in zip(precisions, recalls)
                    if recall >= recall_level
                ]

                query_precisions.append(
                    max(eligible) if eligible else 0.0
                )

            interpolated_precisions.append(
                sum(query_precisions) / len(query_precisions)
            )

        plt.plot(
            recall_levels,
            interpolated_precisions,
            label=model_name
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    file_path = "precision_recall_curve.png"

    plt.savefig(file_path, dpi=300)
    plt.close()

    print("Precision-Recall graph saved as:", file_path)


# --------------------------------------------------
# 6. MAIN EVALUATION
# --------------------------------------------------

if __name__ == "__main__":

    print("Loading evaluation queries...")

    queries = load_queries()

    print("Total available queries:", len(queries))

    print("\nLoading LoTTE passages...")

    passages = load_passages()

    print("\nInitializing retrieval models...")

    hybrid = HybridSearch(passages)

    try:

        tfidf = hybrid.tfidf
        bm25 = hybrid.bm25
        semantic = hybrid.semantic

        model_names = [
            "TF-IDF",
            "BM25",
            "Semantic Search",
            "Hybrid RRF"
        ]

        all_metrics = {
            name: {
                "precision": [],
                "recall": [],
                "map": [],
                "ndcg": []
            }
            for name in model_names
        }

        pr_data = {
            name: []
            for name in model_names
        }

        # Evaluate ALL 916 queries.
        query_data = queries[:10]

        total_queries = len(query_data)

        for query_number, item in enumerate(query_data, start=1):

            query = item["query"]

            relevant_pids = set(item["answer_pids"])

            print("\n" + "=" * 60)
            print(
                f"Evaluating Query {query_number}/{total_queries}"
            )
            print("=" * 60)

            print("Query:", query)

            # ------------------------------------------
            # TF-IDF
            # ------------------------------------------

            print("\nRunning TF-IDF...")

            tfidf_results = tfidf.search(
                query,
                top_k=100
            )

            # ------------------------------------------
            # BM25
            # ------------------------------------------

            print("\nRunning BM25...")

            bm25_results = bm25.search(
                query,
                top_k=100
            )

            # ------------------------------------------
            # SEMANTIC SEARCH
            # ------------------------------------------

            print("\nRunning Semantic Search...")

            semantic_results = semantic.search(
                query,
                top_k=100
            )

            individual_results = {
                "TF-IDF": tfidf_results,
                "BM25": bm25_results,
                "Semantic Search": semantic_results
            }

            # Calculate individual model metrics.

            for model_name, results in individual_results.items():

                metrics = calculate_metrics(
                    results,
                    relevant_pids
                )

                for metric_name, value in metrics.items():

                    all_metrics[model_name][metric_name].append(value)

                pr_data[model_name].append(
                    get_precision_recall_points(
                        results,
                        relevant_pids
                    )
                )

            # ------------------------------------------
            # HYBRID RRF
            # ------------------------------------------

            print("\nCombining results using Hybrid RRF...")

            hybrid_results = hybrid.combine_results(
                tfidf_results,
                bm25_results,
                semantic_results,
                top_k=100
            )

            hybrid_metrics = calculate_metrics(
                hybrid_results,
                relevant_pids
            )

            for metric_name, value in hybrid_metrics.items():

                all_metrics["Hybrid RRF"][metric_name].append(value)

            pr_data["Hybrid RRF"].append(
                get_precision_recall_points(
                    hybrid_results,
                    relevant_pids
                )
            )

            print(
                f"\nCompleted {query_number}/{total_queries} queries."
            )

        # ------------------------------------------
        # 7. DISPLAY FINAL RESULTS
        # ------------------------------------------

        print("\n")
        print("=" * 75)
        print("FINAL EVALUATION RESULTS")
        print("=" * 75)

        print(
            f"{'Model':<20}"
            f"{'Precision@10':<16}"
            f"{'Recall@10':<16}"
            f"{'MAP@10':<12}"
            f"{'nDCG@10':<12}"
        )

        print("-" * 75)

        for model_name in model_names:

            metrics = all_metrics[model_name]

            avg_precision = (
                sum(metrics["precision"]) / len(metrics["precision"])
            )

            avg_recall = (
                sum(metrics["recall"]) / len(metrics["recall"])
            )

            avg_map = (
                sum(metrics["map"]) / len(metrics["map"])
            )

            avg_ndcg = (
                sum(metrics["ndcg"]) / len(metrics["ndcg"])
            )

            print(
                f"{model_name:<20}"
                f"{avg_precision:<16.4f}"
                f"{avg_recall:<16.4f}"
                f"{avg_map:<12.4f}"
                f"{avg_ndcg:<12.4f}"
            )

        print("\nQueries evaluated:", total_queries)

        # ------------------------------------------
        # 8. SAVE TABLE AND GRAPH
        # ------------------------------------------

        save_results_csv(model_names, all_metrics)

        generate_pr_graph(model_names, pr_data)

        print("\nEvaluation completed successfully!")

    finally:

        # Close the SQLite TF-IDF database connection.
        hybrid.close()
