
# contentBased recommendation sys

## structure
```text
recommender_basedOnContent/
├── recommender/
│   ├── __init__.py
│   ├── data.py              # Data loading & preprocessing
│   ├── profiles.py          # User profile construction
│   ├── recommend.py         # Multi-interest & single-user recommendation
│   ├── evaluation.py        # Precision, Recall, Hit@1 metrics
│   ├── candidates.py        # Candidate pool generation
│   ├── llm.py               # LLaMA-based recommendation explanation
│   ├── embeddings.py        # Product text embeddings (SentenceTransformer)
│   └── main.py              # Entry point for training & evaluation
├── scripts/
│   ├── run_grid_search.py   # Hyperparameter grid search
│   └── demo_single_user.py  # Example: single-user recommendation + LLaMA explanation
├── requirements.txt
└── README.md

```

## usage

1. install dependence：
   ```bash
   pip install -r requirements.txt
   ```

3. run：
   ```bash
   python -m recommender.main
   python scripts/run_grid_search.py
   ```
## Single-User Recommendation + Explanation
This will:

* Build user profiles
* Recommend top-K items for a target user
* Load meta_Beauty.json to map ASIN → product title
* Use a local LLaMA model to generate natural language explanations for each recommendation
```bash
python scripts/demo_single_user.py
```
## Training & Evaluation
Run the main training/evaluation pipeline:
   ```bash
   python -m recommender.main
   ```
Or run a grid search over hyperparameters:
 ```bash
  python scripts/run_grid_search.py
 ```
 ## data
https://www.kaggle.com/datasets/jmourad100/amazon-product-reviews-data-5core-2014/code
