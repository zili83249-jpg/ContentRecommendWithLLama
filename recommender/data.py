import torch
import pandas as pd
import pickle
import json
import re


def load_embeddings(load_path, device="cuda"):
    """
    Load item embeddings from pickle file.
    Returns:
        item_ids: np.ndarray[str]
        embeddings: torch.FloatTensor on the specified device
    """
    with open(load_path, 'rb') as f:
        df = pickle.load(f)
    item_ids = df['item_id'].values
    emb_cols = [c for c in df.columns if c != 'item_id']
    embeddings = torch.tensor(df[emb_cols].values, device=device, dtype=torch.float32)
    return item_ids, embeddings


def load_review_data(file_path):
    """
    Load review data (JSON lines format) into DataFrame.
    """
    with open(file_path, 'r') as f:
        data = [json.loads(line) for line in f]
    return pd.DataFrame(data)


def clean_text(text):
    """
    Basic text cleaning:
    - lowercase
    - remove HTML tags
    - remove non-alphanumeric characters
    - normalize whitespace
    """
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_reviews(df):
    """
    Preprocess review DataFrame:
    - Add text field with sentiment + summary + reviewText
    - Standardize column names
    Returns: DataFrame with ['user_id','item_id','text','rating','timestamp']
    """
    def rating_to_sentiment(r):
        return {
            1: "very dissatisfied",
            2: "dissatisfied",
            3: "neutral",
            4: "satisfied",
            5: "very satisfied"
        }.get(int(r), "neutral")

    def row_text(row):
        sentiment = rating_to_sentiment(row["overall"])
        summary = row.get("summary", "")
        review = row.get("reviewText", "")
        return clean_text(f"User sentiment: {sentiment}. {summary} {review}")

    df['text'] = df.apply(row_text, axis=1)
    df['user_id'] = df['reviewerID']
    df['item_id'] = df['asin']
    df['rating'] = df['overall']
    df['timestamp'] = df['unixReviewTime']
    return df[['user_id', 'item_id', 'text', 'rating', 'timestamp']]


def split_train_test_by_time(df, test_size=0.2):
    """
    Split train/test sets by chronological order for each user.
    """
    df_sorted = df.sort_values(['user_id', 'timestamp'])
    train, test = [], []
    for user, group in df_sorted.groupby('user_id'):
        n = len(group)
        split = int(n * (1 - test_size))
        train.append(group.iloc[:split])
        test.append(group.iloc[split:])
    return pd.concat(train), pd.concat(test)
