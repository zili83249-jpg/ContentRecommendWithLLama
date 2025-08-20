# -*- coding: utf-8 -*-
import pandas as pd
from .data import load_embeddings, load_review_data, preprocess_reviews, split_train_test_by_time
from .profiles import build_user_profiles, sanity_check
from .recommend import recommend_multi_interest
from .evaluation import evaluate_hit_at_1, precision_recall_by_threshold
from .candidates import build_test_candidate_pool


def main(n_clusters=1, lambda_decay=0.01, verbose=False):
    review_path = "Beauty_5.json"
    emb_path = "product_embeddings.pkl"

    # Load data
    product_item_ids, product_embeddings = load_embeddings(emb_path, device="cuda")
    review_df = load_review_data(review_path)
    processed = preprocess_reviews(review_df)
    train_df, test_df = split_train_test_by_time(processed)

    # Build user profiles
    user_ids, user_matrix, purchased_items = build_user_profiles(
        train_df, product_item_ids, product_embeddings,
        lambda_decay=lambda_decay,
        n_clusters=n_clusters
    )

    sanity_check(product_embeddings)

    # Select top active users
    user_pos_counts = (
        test_df[test_df['rating'] > 3]
        .groupby("user_id")["item_id"]
        .count()
    )
    sorted_users = user_pos_counts.sort_values(ascending=False)
    top_active_users = sorted_users.index[:200]

    # Candidate Pool Option 1: 1 positive + 9 negatives
    pool_opt1 = build_test_candidate_pool(
        test_df, train_df, product_item_ids,
        user_list=top_active_users,
        num_negatives=9,
        max_positives=1
    )
    qualified_user_ids = list(pool_opt1.keys())[:50]
    qualified_idx = [user_ids.index(uid) for uid in qualified_user_ids]
    user_ids_subset = qualified_user_ids
    user_matrix_subset = user_matrix[qualified_idx]

    # Recommendation with Option 1
    recs_opt1 = recommend_multi_interest(
        user_ids_subset, user_matrix_subset, purchased_items,
        product_item_ids, product_embeddings,
        k=10, batch_size=64,
        candidate_pools={uid: pool_opt1[uid] for uid in user_ids_subset}
    )

    hit_result = evaluate_hit_at_1(recs_opt1, test_df)

    # Candidate Pool Option 2: 5 positives + 5 negatives
    pool_opt2 = build_test_candidate_pool(
        test_df, train_df, product_item_ids,
        user_list=user_ids_subset,
        num_negatives=5,
        max_positives=5
    )

    # Recommendation with Option 2
    recs_opt2 = recommend_multi_interest(
        user_ids_subset, user_matrix_subset, purchased_items,
        product_item_ids, product_embeddings,
        k=10, batch_size=64,
        candidate_pools=pool_opt2
    )

    # Precision & Recall evaluation
    prec, recall = precision_recall_by_threshold(
        user_ids_subset, user_matrix_subset, purchased_items,
        test_df, product_item_ids, product_embeddings,
        candidate_pools=pool_opt2,
        threshold=0.5,
        eval_name="Option2 Evaluation",
        return_result=True
    )

    if verbose:
        print(f"[Result] n_clusters={n_clusters}, lambda_decay={lambda_decay}")
        print(f" - Hit@1: {hit_result:.4f}")
        print(f" - Precision@10: {prec:.4f}, Recall@10: {recall:.4f}")

    return {
        "n_clusters": n_clusters,
        "lambda_decay": lambda_decay,
        "hit@1": hit_result,
        "precision@10": prec,
        "recall@10": recall
    }


def run_grid_search():
    """Run grid search over cluster and lambda parameters."""
    cluster_options = [1, 2, 3]
    lambda_options = [0.005, 0.01, 0.02]

    results = []
    for n_clusters in cluster_options:
        for lambda_decay in lambda_options:
            print(f"Running for n_clusters={n_clusters}, lambda_decay={lambda_decay}")
            result = main(n_clusters=n_clusters, lambda_decay=lambda_decay, verbose=True)
            results.append(result)

    df = pd.DataFrame(results)
    df = df.sort_values(by="hit@1", ascending=False)
    print("\n========== Grid Search Results ==========")
    print(df.to_string(index=False))
    best = df.iloc[0]
    print(f"\nBest Config: n_clusters={best['n_clusters']}, lambda_decay={best['lambda_decay']}")


# def try_generate_paper_figures():
#     """Optional: try to generate paper-style figures if module is available."""
#     try:
#         from paper_figs import generate_paper_figures
#     except Exception as e:
#         print(f"[Info] paper_figs not available, skip figure generation. Reason: {e}")
#         return
#     generate_paper_figures(
#         review_path="Beauty_5.json",
#         emb_path="product_embeddings.pkl",
#         outdir="figs",
#         cluster_options=(1, 2, 3),
#         lambda_options=(0.005, 0.01, 0.02),
#         k_max=10
#     )


if __name__ == "__main__":
    # Run grid search and optionally generate figures
    run_grid_search()
    #try_generate_paper_figures()
