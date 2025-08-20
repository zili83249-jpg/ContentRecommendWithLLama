from recommender.main import main
from recommender.recommend_for_single_user import recommend_for_single_user
from recommender.llm import load_llama_model, explain_recommendation_llama
import pandas as pd
import ast


def load_product_data(file_path):
    """Load product metadata JSON into DataFrame."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [ast.literal_eval(line) for line in f]
    return pd.DataFrame(data)


if __name__ == "__main__":
    # Run main pipeline to build embeddings, profiles, and evaluation
    result = main(n_clusters=3, lambda_decay=0.005, verbose=True)

    # Select target user and generate recommendations
    target_user = result["user_ids"][0]
    recs = recommend_for_single_user(
        target_user,
        result["user_matrix"],
        result["user_ids"],
        result["purchased_items"],
        result["product_item_ids"],
        result["product_embeddings"],
        k=5
    )

    # Load product metadata and map ASIN to title
    product_df = load_product_data("meta_Beauty.json")
    asin_to_title = dict(zip(product_df["asin"], product_df.get("title", ["Unknown product"] * len(product_df))))

    # Build user history text
    user_history = " ".join(result["train_df"][result["train_df"]["user_id"] == target_user]["text"].tolist())

    # Prepare recommended items with titles
    rec_items_info = [
        {"id": iid, "title": asin_to_title.get(iid, "Unknown product")}
        for iid, score in recs
    ]

    # Load LLaMA model and generate explanations
    tokenizer, model = load_llama_model("/root/autodl-tmp/models/llamaTest")
    reason_text = explain_recommendation_llama(target_user, user_history, rec_items_info, tokenizer, model)

    # Print results
    print("\n===== Recommendations =====")
    for item in rec_items_info:
        print(f"Product ID: {item['id']} | Title: {item['title']}")

    print("\n===== LLaMA Explanation =====")
    print(reason_text)
