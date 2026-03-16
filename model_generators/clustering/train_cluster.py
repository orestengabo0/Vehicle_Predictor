from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "dummy-data" / "vehicles_ml_dataset.csv"
MODEL_PATH = Path(__file__).resolve().parent / "clustering_model.pkl"

SEGMENT_FEATURES = ["estimated_income", "selling_price"]
SEGMENT_LABELS = ["Economy", "Standard", "Premium", "Luxury", "Elite"]


def _remove_percentile_outliers(
    frame: pd.DataFrame, columns: list, lower_pct: float = 2.0, upper_pct: float = 98.0
) -> pd.DataFrame:
    filtered = frame.copy()
    for col in columns:
        lo = filtered[col].quantile(lower_pct / 100)
        hi = filtered[col].quantile(upper_pct / 100)
        filtered = filtered[(filtered[col] >= lo) & (filtered[col] <= hi)]
    return filtered if not filtered.empty else frame


def _trim_intracluster_outliers(
    X: np.ndarray, labels: np.ndarray, n_std: float = 1.5
) -> np.ndarray:
    """Return boolean mask keeping points within n_std of their cluster centre in each dimension."""
    mask = np.ones(len(X), dtype=bool)
    for label in np.unique(labels):
        idx = labels == label
        cluster_X = X[idx]
        mean = cluster_X.mean(axis=0)
        std = cluster_X.std(axis=0)
        std[std == 0] = 1.0
        within = np.all(np.abs(cluster_X - mean) <= n_std * std, axis=1)
        mask[idx] = within
    return mask


# ── Load & clean data ──────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
working_df = _remove_percentile_outliers(df.dropna(subset=SEGMENT_FEATURES).copy(), SEGMENT_FEATURES)
X_raw = working_df[SEGMENT_FEATURES].values

# ── Initial clustering with all defined segments ─────────────────────────────
best_k = len(SEGMENT_LABELS)
best_pipeline = Pipeline([
    ("log", FunctionTransformer(np.log1p, validate=False)),
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(n_clusters=best_k, random_state=42, n_init=50, max_iter=500)),
])
best_labels = best_pipeline.fit_predict(X_raw)

# ── Two-round intra-cluster refinement ────────────────────────────────────────
current_pipeline = best_pipeline
current_labels = best_labels

for _round in range(3):
    X_trans = current_pipeline[:-1].transform(working_df[SEGMENT_FEATURES].values)
    keep_mask = _trim_intracluster_outliers(X_trans, current_labels, n_std=1.0)
    trimmed = working_df[keep_mask].reset_index(drop=True)
    if len(trimmed) < best_k * 3:   # safety: don't over-trim
        break
    working_df = trimmed
    current_pipeline = Pipeline([
        ("log", FunctionTransformer(np.log1p, validate=False)),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=best_k, random_state=42, n_init=50, max_iter=500)),
    ])
    current_labels = current_pipeline.fit_predict(working_df[SEGMENT_FEATURES].values)

clustering_pipeline = current_pipeline
X_refined = working_df[SEGMENT_FEATURES].values
final_labels = current_labels
working_df["cluster_id"] = final_labels

# ── Build label mapping sorted by mean income ─────────────────────────────────
kmeans_step = clustering_pipeline.named_steps["kmeans"]
centers_scaled = kmeans_step.cluster_centers_
sorted_by_income = centers_scaled[:, 0].argsort()
cluster_mapping = {
    int(sorted_by_income[i]): SEGMENT_LABELS[i]
    for i in range(best_k)
}

working_df["client_class"] = working_df["cluster_id"].map(cluster_mapping)
joblib.dump(clustering_pipeline, MODEL_PATH)

# ── Metrics ────────────────────────────────────────────────────────────────────
X_refined_transformed = clustering_pipeline[:-1].transform(X_refined)
silhouette_avg = round(silhouette_score(X_refined_transformed, final_labels), 4)

cv_income = round(
    working_df["estimated_income"].std() / working_df["estimated_income"].mean() * 100, 2
)
cv_price = round(
    working_df["selling_price"].std() / working_df["selling_price"].mean() * 100, 2
)

# ── Summaries ──────────────────────────────────────────────────────────────────
cluster_summary = (
    working_df.groupby("client_class")[SEGMENT_FEATURES]
    .mean()
    .reset_index()
    .rename(columns={
        "estimated_income": "avg_income",
        "selling_price": "avg_selling_price",
    })
)
cluster_counts = working_df["client_class"].value_counts().reset_index()
cluster_counts.columns = ["client_class", "count"]
cluster_summary = cluster_summary.merge(cluster_counts, on="client_class")

cv_by_cluster = (
    working_df.groupby("client_class")[SEGMENT_FEATURES]
    .agg(["mean", "std"])
    .reset_index()
)
cv_by_cluster.columns = [
    "client_class", "income_mean", "income_std", "price_mean", "price_std"
]
cv_by_cluster["CV Income (%)"] = (
    cv_by_cluster["income_std"] / cv_by_cluster["income_mean"] * 100
).round(2)
cv_by_cluster["CV Price (%)"] = (
    cv_by_cluster["price_std"] / cv_by_cluster["price_mean"] * 100
).round(2)

comparison_df = working_df[
    ["client_name", "estimated_income", "selling_price", "client_class"]
].copy()


def predict_cluster_label(income: float, price: float) -> str:
    cluster_id = int(clustering_pipeline.predict([[income, price]])[0])
    return cluster_mapping.get(cluster_id, f"Segment {cluster_id + 1}")


def evaluate_clustering_model():
    return {
        "silhouette": silhouette_avg,
        "best_k": best_k,
        "cv_income": cv_income,
        "cv_price": cv_price,
        "summary": cluster_summary.to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
        "cv_table": cv_by_cluster[
            ["client_class", "CV Income (%)", "CV Price (%)"]
        ].to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
            index=False,
        ),
    }