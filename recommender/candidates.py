import numpy as np

def build_test_candidate_pool(
        test_df,
        train_df,
        product_item_ids,
        user_list,
        num_negatives=5,
        max_positives=5
):
    """
    Build candidate pool for each user:
    - Positives: items with positive feedback from test set
    - Negatives: randomly sampled unseen items
    """
    user_test_items = test_df[test_df['rating'] > 3].groupby("user_id")["item_id"].apply(list).to_dict()
    user_train_items = train_df.groupby("user_id")["item_id"].apply(set).to_dict()
    all_items_set = set(product_item_ids)
    user_candidate_pool = {}

    for user_id in user_list:
        pos_items = user_test_items.get(user_id, [])
        if len(pos_items) == 0:
            continue
        pos_items = pos_items[:max_positives]

        # Exclude items already seen in train or test
        train_seen = user_train_items.get(user_id, set())
        test_seen = set(user_test_items.get(user_id, []))
        seen_items = train_seen | test_seen
        available_negatives = list(all_items_set - seen_items)

        if len(available_negatives) < num_negatives:
            continue

        # Sample negative items from unseen items
        neg_items = np.random.choice(available_negatives, num_negatives, replace=False)
        pool = list(pos_items) + list(neg_items)
        user_candidate_pool[user_id] = pool

    print(f"[Candidate Pool] built for {len(user_candidate_pool)} users with {max_positives + num_negatives} items each.")
    return user_candidate_pool
