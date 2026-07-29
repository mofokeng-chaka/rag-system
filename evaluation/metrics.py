"""
Evaluation Framework for the RAG System
Measures precision, recall, MRR, NDCG for different search strategies and chunking approaches.
"""

import json
import math
import numpy as np
from typing import List, Dict, Any


# ============ Evaluation Metrics ============

def cosine_similarity(vec_a, vec_b):
    """Calculate cosine similarity between two vectors."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Calculate precision@k."""
    retrieved_at_k = retrieved[:k]
    relevant_count = sum(1 for doc in retrieved_at_k if doc in relevant)
    return relevant_count / k if k > 0 else 0.0


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Calculate recall@k."""
    retrieved_at_k = retrieved[:k]
    relevant_count = sum(1 for doc in retrieved_at_k if doc in relevant)
    return relevant_count / len(relevant) if relevant else 0.0


def mean_reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    """Calculate Mean Reciprocal Rank (MRR)."""
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Calculate Normalized Discounted Cumulative Gain (NDCG@k)."""
    # Calculate DCG
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k]):
        relevance = 1.0 if doc_id in relevant else 0.0
        dcg += relevance / math.log2(i + 2)  # i+2 because log2(1) = 0

    # Calculate ideal DCG (all relevant docs at the top)
    ideal_order = sorted(
        retrieved[:k],
        key=lambda x: 1 if x in relevant else 0,
        reverse=True
    )
    idcg = 0.0
    num_relevant = min(len(relevant), k)
    for i in range(num_relevant):
        idcg += 1.0 / math.log2(i + 2)

    return dcg / idcg if idcg > 0 else 0.0


def f1_score(precision: float, recall: float) -> float:
    """Calculate F1 score from precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


# ============ Evaluation Test Suite ============

# Test queries with expected relevant document chunks
EVALUATION_QUERIES = [
    {
        "query": "How to create an S3 bucket with versioning enabled?",
        "relevant_chunks": ["s3_create_bucket", "s3_versioning_config"],
        "category": "howto"
    },
    {
        "query": "What are the limits for Lambda function timeout?",
        "relevant_chunks": ["lambda_limits", "lambda_timeout_config"],
        "category": "factual"
    },
    {
        "query": "Compare ECS and EKS for container orchestration",
        "relevant_chunks": ["ecs_overview", "eks_overview", "container_comparison"],
        "category": "comparison"
    },
    {
        "query": "How to set up VPC peering between two accounts?",
        "relevant_chunks": ["vpc_peering_setup", "cross_account_networking"],
        "category": "howto"
    },
    {
        "query": "What is the difference between IAM roles and policies?",
        "relevant_chunks": ["iam_roles", "iam_policies", "iam_concepts"],
        "category": "conceptual"
    },
    {
        "query": "How to troubleshoot high latency in API Gateway?",
        "relevant_chunks": ["apigw_latency", "apigw_troubleshooting", "apigw_caching"],
        "category": "troubleshooting"
    },
    {
        "query": "Best practices for DynamoDB table design with single-table pattern",
        "relevant_chunks": ["dynamodb_design", "single_table_pattern", "dynamodb_best_practices"],
        "category": "best_practices"
    },
    {
        "query": "How does CloudFront cache invalidation work?",
        "relevant_chunks": ["cloudfront_cache", "cloudfront_invalidation"],
        "category": "conceptual"
    }
]


def run_evaluation(search_function, k_values=[1, 3, 5, 10]):
    """Run full evaluation suite against a search function."""
    results = {
        'overall': {},
        'by_category': {},
        'by_query': [],
        'k_values': k_values
    }

    all_mrr = []
    all_precision = {k: [] for k in k_values}
    all_recall = {k: [] for k in k_values}
    all_ndcg = {k: [] for k in k_values}
    category_results = {}

    for test_case in EVALUATION_QUERIES:
        query = test_case['query']
        relevant = test_case['relevant_chunks']
        category = test_case['category']

        # Execute search
        search_results = search_function(query)
        retrieved_ids = [r.get('chunk_id', '') for r in search_results]

        # Calculate metrics
        mrr = mean_reciprocal_rank(retrieved_ids, relevant)
        all_mrr.append(mrr)

        query_metrics = {
            'query': query,
            'category': category,
            'mrr': mrr,
            'metrics_at_k': {}
        }

        for k in k_values:
            p = precision_at_k(retrieved_ids, relevant, k)
            r = recall_at_k(retrieved_ids, relevant, k)
            n = ndcg_at_k(retrieved_ids, relevant, k)

            all_precision[k].append(p)
            all_recall[k].append(r)
            all_ndcg[k].append(n)

            query_metrics['metrics_at_k'][k] = {
                'precision': p,
                'recall': r,
                'ndcg': n,
                'f1': f1_score(p, r)
            }

        results['by_query'].append(query_metrics)

        # Aggregate by category
        if category not in category_results:
            category_results[category] = {'mrr': [], 'precision': [], 'recall': [], 'ndcg': []}
        category_results[category]['mrr'].append(mrr)
        category_results[category]['precision'].append(query_metrics['metrics_at_k'][5]['precision'])
        category_results[category]['recall'].append(query_metrics['metrics_at_k'][5]['recall'])
        category_results[category]['ndcg'].append(query_metrics['metrics_at_k'][5]['ndcg'])

    # Compute overall averages
    results['overall'] = {
        'mean_mrr': float(np.mean(all_mrr)),
        'metrics_at_k': {}
    }
    for k in k_values:
        results['overall']['metrics_at_k'][k] = {
            'mean_precision': float(np.mean(all_precision[k])),
            'mean_recall': float(np.mean(all_recall[k])),
            'mean_ndcg': float(np.mean(all_ndcg[k])),
            'mean_f1': float(f1_score(np.mean(all_precision[k]), np.mean(all_recall[k])))
        }

    # Compute category averages
    for category, metrics in category_results.items():
        results['by_category'][category] = {
            'mean_mrr': float(np.mean(metrics['mrr'])),
            'mean_precision@5': float(np.mean(metrics['precision'])),
            'mean_recall@5': float(np.mean(metrics['recall'])),
            'mean_ndcg@5': float(np.mean(metrics['ndcg']))
        }

    return results


def compare_strategies(search_functions: Dict[str, Any], k_values=[1, 3, 5, 10]):
    """Compare multiple search strategies side by side."""
    comparison = {}

    for strategy_name, search_fn in search_functions.items():
        print(f"Evaluating strategy: {strategy_name}")
        comparison[strategy_name] = run_evaluation(search_fn, k_values)

    # Generate comparison summary
    summary = []
    for strategy, results in comparison.items():
        summary.append({
            'strategy': strategy,
            'mrr': results['overall']['mean_mrr'],
            'precision@5': results['overall']['metrics_at_k'][5]['mean_precision'],
            'recall@5': results['overall']['metrics_at_k'][5]['mean_recall'],
            'ndcg@5': results['overall']['metrics_at_k'][5]['mean_ndcg']
        })

    # Sort by NDCG@5
    summary.sort(key=lambda x: x['ndcg@5'], reverse=True)

    return {
        'detailed_results': comparison,
        'summary': summary,
        'best_strategy': summary[0]['strategy'] if summary else None
    }


def evaluate_embedding_quality(embeddings_model_a, embeddings_model_b, labels):
    """Evaluate and compare embedding quality between two models."""
    results = {
        'model_a': {'intra_class_sim': [], 'inter_class_sim': []},
        'model_b': {'intra_class_sim': [], 'inter_class_sim': []}
    }

    # Group embeddings by label
    for model_name, embeddings in [('model_a', embeddings_model_a), ('model_b', embeddings_model_b)]:
        groups = {}
        for emb, label in zip(embeddings, labels):
            if label not in groups:
                groups[label] = []
            groups[label].append(emb)

        # Intra-class similarity (should be high)
        for label, group_embs in groups.items():
            for i in range(len(group_embs)):
                for j in range(i + 1, len(group_embs)):
                    sim = cosine_similarity(group_embs[i], group_embs[j])
                    results[model_name]['intra_class_sim'].append(sim)

        # Inter-class similarity (should be low)
        all_labels = list(groups.keys())
        for i in range(len(all_labels)):
            for j in range(i + 1, len(all_labels)):
                for emb_a in groups[all_labels[i]][:5]:
                    for emb_b in groups[all_labels[j]][:5]:
                        sim = cosine_similarity(emb_a, emb_b)
                        results[model_name]['inter_class_sim'].append(sim)

    # Compute summary
    summary = {}
    for model_name in ['model_a', 'model_b']:
        intra = results[model_name]['intra_class_sim']
        inter = results[model_name]['inter_class_sim']
        summary[model_name] = {
            'mean_intra_class_similarity': float(np.mean(intra)) if intra else 0,
            'mean_inter_class_similarity': float(np.mean(inter)) if inter else 0,
            'contrast': float(np.mean(intra) - np.mean(inter)) if intra and inter else 0
        }

    return summary


if __name__ == "__main__":
    # Example usage
    print("RAG System Evaluation Framework")
    print("=" * 50)
    print(f"Test queries: {len(EVALUATION_QUERIES)}")
    print("Categories:", set(q['category'] for q in EVALUATION_QUERIES))
    print("\nMetrics supported:")
    print("- Precision@K")
    print("- Recall@K")
    print("- Mean Reciprocal Rank (MRR)")
    print("- Normalized Discounted Cumulative Gain (NDCG@K)")
    print("- F1 Score")
    print("- Embedding quality (intra/inter-class similarity)")
