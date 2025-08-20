import torch
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans


def build_user_profiles(
        train_df,
        product_item_ids,
        product_embeddings,
        lambda_decay=0.01,
        history_size=20,
        n_clusters=1
):
    """
    Build multi-interest user profiles from positive interactions.
    Returns:
        user_ids (list[str])
        user_matrix (torch.FloatTensor): shape [num_users, n_clusters, dim]
        purchased_items (dict[str, set[str]]): items seen in training per user
    """
    id_to_idx = {iid: idx for idx, iid in enumerate(product_item_ids)}
    user_profiles, user_ids = [], []
    purchased_items = {}

    user_groups = train_df.sort_values(['user_id', 'timestamp']).groupby('user_id')

    for user_id, group in tqdm(user_groups, desc="Building user profiles"):
        # Keep only positive feedback (>3), else fallback to zeros
        group = group[group['rating'] > 3]
        if group.empty:
            avg_embs = [torch.zeros(product_embeddings.shape[1], device=product_embeddings.device)
                        for _ in range(n_clusters)]
            user_profiles.append(torch.stack(avg_embs))
            user_ids.append(user_id)
            purchased_items[user_id] = set()
            continue

        # Limit to recent history and extract fields
        group = group.tail(history_size)
        items = group['item_id'].values
        times = group['timestamp'].values
        ratings = group['rating'].values

        # Time-decay and rating-scaled weights
        weights = np.exp(-lambda_decay * (times.max() - times)) * (ratings / 5.0)
        indices = [id_to_idx[iid] for iid in items if iid in id_to_idx]

        if not indices:
            # No valid embeddings found for this user's items
            avg_embs = [torch.zeros(product_embeddings.shape[1], device=product_embeddings.device)
                        for _ in range(n_clusters)]
        else:
            emb = product_embeddings[indices].cpu().numpy()
            w = weights

            if len(indices) < 5:
                # Few items: use weighted average profile
                denom = w.sum()
                avg_emb = (emb * w[:, None]).sum(axis=0) / (denom + 1e-8)
                avg_embs = [torch.tensor(avg_emb, device=product_embeddings.device)]
                # Pad to n_clusters with zeros
                while len(avg_embs) < n_clusters:
                    avg_embs.append(torch.zeros(product_embeddings.shape[1], device=product_embeddings.device))
            else:
                # Enough items: cluster interests, then weighted centroid per cluster
                kmeans = KMeans(n_clusters=min(n_clusters, len(indices)), random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(emb)
                avg_embs = []
                for cid in range(kmeans.n_clusters):
                    mask = cluster_labels == cid
                    emb_c = emb[mask]
                    w_c = w[mask]
                    denom = w_c.sum()
                    if denom < 1e-8:
                        avg = emb_c.mean(axis=0)
                    else:
                        avg = (emb_c * w_c[:, None]).sum(axis=0) / denom
                    avg_embs.append(torch.tensor(avg, device=product_embeddings.device))
                # Pad to n_clusters with zeros if needed
                while len(avg_embs) < n_clusters:
                    avg_embs.append(torch.zeros(product_embeddings.shape[1], device=product_embeddings.device))

        user_profiles.append(torch.stack(avg_embs))
        user_ids.append(user_id)
        purchased_items[user_id] = set(items)

    user_matrix = torch.stack(user_profiles).to(torch.float32)
    return user_ids, user_matrix, purchased_items


def sanity_check(product_embeddings):
    """Quick self-similarity check to validate embedding normalization flow."""
    idx = np.random.randint(0, product_embeddings.shape[0])
    vec = product_embeddings[idx]
    norm_vec = torch.nn.functional.normalize(vec, dim=0)
    sim = torch.dot(norm_vec, norm_vec).item()
    print(f"[Sanity Check] Cosine of identical vector: {sim:.6f}")
