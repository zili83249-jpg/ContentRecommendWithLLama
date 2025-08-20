import torch

def recommend_for_single_user(
    user_id,
    user_matrix,
    user_ids,
    purchased_items,
    product_item_ids,
    product_embeddings,
    k=10,
    candidate_pool=None
):
    """Return top-k (item_id, score) for a single user using multi-interest embeddings."""
    # Normalize item embeddings once for cosine similarity
    item_norm = torch.nn.functional.normalize(product_embeddings, dim=1)
    item_id_to_idx = {iid: idx for idx, iid in enumerate(product_item_ids)}

    # Resolve user index and validate existence
    if user_id not in user_ids:
        raise ValueError(f"User {user_id} not found in user_ids list.")
    user_idx = user_ids.index(user_id)

    # Normalize the user's multi-interest vectors (shape: n_clusters, d)
    user_interests = user_matrix[user_idx]
    user_interests = torch.nn.functional.normalize(user_interests, dim=1)

    # Build candidate pool and map to embedding indices
    pool_items = candidate_pool if candidate_pool is not None else product_item_ids
    pool_indices = [item_id_to_idx[iid] for iid in pool_items if iid in item_id_to_idx]
    pool_item_norm = item_norm[pool_indices]

    # Compute similarity: take the max over interests for each candidate item
    sim_matrix = torch.matmul(user_interests, pool_item_norm.T)      # (n_clusters, |pool|)
    max_sim, _ = sim_matrix.max(dim=0)                               # (|pool|,)

    # Select top-k by similarity and filter out items already seen by the user
    topk_scores, topk_indices = torch.topk(max_sim, k)
    recs = []
    seen = purchased_items.get(user_id, set())
    for idx in topk_indices.cpu().tolist():
        iid = pool_items[idx]
        if iid not in seen:
            recs.append((iid, float(max_sim[idx].cpu().numpy())))
        if len(recs) >= k:
            break

    return recs
