import torch
from tqdm import tqdm


def recommend_multi_interest(
        user_ids,
        user_matrix,
        purchased_items,
        product_item_ids,
        product_embeddings,
        k=10,
        batch_size=64,
        candidate_pools=None
):
    """Recommend items using multi-interest user representations."""
    # Normalize item embeddings
    item_norm = torch.nn.functional.normalize(product_embeddings, dim=1)
    recommendations = {}
    n_users, n_clusters, d = user_matrix.shape

    # Precompute item index mapping
    item_id_to_idx = {iid: idx for idx, iid in enumerate(product_item_ids)}

    for start in tqdm(range(0, n_users, batch_size), desc="Batch recommending"):
        end = min(start + batch_size, n_users)
        batch_user = user_matrix[start:end]  # (B, n_clusters, d)
        batch_user = torch.nn.functional.normalize(batch_user, dim=2)

        for i, user_idx in enumerate(range(start, end)):
            user_id = user_ids[user_idx]

            # Use controlled candidate pool if provided
            if candidate_pools is not None:
                pool_items = candidate_pools.get(user_id, product_item_ids)
            else:
                pool_items = product_item_ids

            # Convert pool items to indices
            pool_indices = [item_id_to_idx[iid] for iid in pool_items if iid in item_id_to_idx]
            pool_item_norm = item_norm[pool_indices]

            user_interests = batch_user[i]  # (n_clusters, d)
            sim_matrix = torch.matmul(user_interests, pool_item_norm.T)  # (n_clusters, pool)
            max_sim, _ = sim_matrix.max(dim=0)  # take best match per item

            # Select top-k candidates (with margin for filtering)
            topk_num = min(k + 50, len(max_sim))
            topk_scores, topk_indices = torch.topk(max_sim, topk_num)

            # Debug: print top items for the first user
            if i == 0:
                print("\n[Debug] Top recommended items for first user:")
                for rank_idx, idx in enumerate(topk_indices[:10].cpu().tolist()):
                    iid = pool_items[idx]
                    sim_score = topk_scores[rank_idx].item()
                    status = "Seen" if iid in purchased_items.get(user_id, set()) else "Unseen"
                    print(f"Rank {rank_idx + 1}: Item {iid}, Similarity {sim_score:.4f}, Status: {status}")

            # Filter out seen items and keep top-k
            recs = []
            for idx in topk_indices.cpu().tolist():
                iid = pool_items[idx]
                if iid not in purchased_items.get(user_id, set()):
                    recs.append(iid)
                if len(recs) >= k:
                    break

            recommendations[user_id] = recs

    return recommendations
