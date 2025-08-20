import numpy as np
import torch


def evaluate(recommendations, test_df, k_values=[5, 10]):
    """Compute Precision@K and Recall@K across users."""
    user_test = test_df.groupby("user_id")["item_id"].apply(set).to_dict()
    results = {}
    for k in k_values:
        precisions, recalls = [], []
        for uid, rec in recommendations.items():
            if uid not in user_test:
                continue
            test_items = user_test[uid]
            hits = len(set(rec[:k]) & test_items)
            precisions.append(hits / k)
            recalls.append(hits / len(test_items) if len(test_items) else 0)
        results[f"Precision@{k}"] = np.mean(precisions)
        results[f"Recall@{k}"] = np.mean(recalls)
    return results


def precision_recall_by_threshold(
        user_ids,
        user_matrix,
        purchased_items,
        test_df,
        product_item_ids,
        product_embeddings,
        candidate_pools,
        threshold=0.5,
        eval_name="Evaluation",
        return_result=False
):
    """Evaluate precision and recall by applying a similarity threshold on candidate pools."""
    item_norm = torch.nn.functional.normalize(product_embeddings, dim=1)
    n_users, n_clusters, d = user_matrix.shape
    item_id_to_idx = {iid: idx for idx, iid in enumerate(product_item_ids)}

    user_test_items = test_df[test_df['rating'] > 3].groupby("user_id")["item_id"].apply(set).to_dict()

    precisions = []
    recalls = []

    for i, user_id in enumerate(user_ids):
        if user_id not in candidate_pools:
            continue

        pool_items = candidate_pools[user_id]
        pool_indices = [item_id_to_idx[iid] for iid in pool_items if iid in item_id_to_idx]
        pool_item_norm = item_norm[pool_indices]

        # Normalize user interest vectors
        user_interests = user_matrix[i]
        user_interests = torch.nn.functional.normalize(user_interests, dim=1)

        # Compute similarity with pool items
        sim_matrix = torch.matmul(user_interests, pool_item_norm.T)
        max_sim, _ = sim_matrix.max(dim=0)

        # Apply threshold
        predict_positive = (max_sim >= threshold).cpu().numpy()
        true_positive = np.array([1 if iid in user_test_items.get(user_id, set()) else 0 for iid in pool_items])

        tp = ((predict_positive == 1) & (true_positive == 1)).sum()
        fp = ((predict_positive == 1) & (true_positive == 0)).sum()
        fn = ((predict_positive == 0) & (true_positive == 1)).sum()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)

        precisions.append(precision)
        recalls.append(recall)

    avg_precision = np.mean(precisions)
    avg_recall = np.mean(recalls)

    if return_result:
        return avg_precision, avg_recall
    else:
        print(f"[{eval_name}] Precision: {avg_precision:.4f}, Recall: {avg_recall:.4f} over {len(precisions)} users")


def evaluate_hit_at_1(recommendations, test_df):
    """Compute Hit@1: whether the first recommended item is a true positive."""
    user_test_items = test_df[test_df['rating'] > 3].groupby("user_id")["item_id"].apply(set).to_dict()
    hits = 0
    total = 0
    for uid, rec in recommendations.items():
        if uid not in user_test_items:
            continue
        true_items = user_test_items[uid]
        if len(true_items) == 0:
            continue
        total += 1
        if rec and rec[0] in true_items:
            hits += 1
    hit_rate = hits / total if total > 0 else 0
    print(f"[Hit@1 Evaluation] hit@1: {hit_rate:.4f} over {total} users")
    return hit_rate
