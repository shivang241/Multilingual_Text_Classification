from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)

from src.preprocessing import clean_dataset, add_language_marker

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "multilingual_news.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    if not DATA_PATH.exists():
        raise SystemExit(
            "Dataset not found. Add data/multilingual_news.csv with columns "
            "text,language,category. See README.md for dataset guidance."
        )

    raw = pd.read_csv(DATA_PATH)
    print(f"Rows before cleaning: {len(raw):,}")
    df = clean_dataset(raw)
    print(f"Rows after cleaning:  {len(df):,}")

    if df.empty:
        raise SystemExit("No usable rows after cleaning. Check the CSV columns and values.")

    # Every language/category pair needs enough examples to appear in the test split.
    pair_counts = df.groupby(["language", "category"]).size()
    too_small = pair_counts[pair_counts < 2]
    if len(too_small):
        print("\nWARNING: Some language/category pairs have fewer than 2 rows:")
        print(too_small.to_string())
        print("Per-language evaluation may be incomplete for these pairs.")

    # Keep the split stratified by category so every category is represented.
    class_counts = df["category"].value_counts()
    if class_counts.min() < 2:
        raise SystemExit(
            "Each category needs at least 2 examples. Collect more labelled examples."
        )

    X = add_language_marker(df["text"].tolist(), df["language"].tolist())
    y = df["category"].tolist()
    indices = list(range(len(df)))

    try:
        train_idx, test_idx = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError as exc:
        raise SystemExit(f"Could not create stratified split: {exc}")

    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=2,
        max_features=250000,
        sublinear_tf=True,
        norm="l2"
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train_vec, y_train)
    predictions = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    results = {
        "rows_after_cleaning": int(len(df)),
        "languages": sorted(df["language"].unique().tolist()),
        "categories": sorted(df["category"].unique().tolist()),
        "accuracy": float(accuracy),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "classification_report": report
    }

    # Language-wise test metrics
    test_meta = df.iloc[test_idx].reset_index(drop=True)
    language_metrics = {}
    for lang in sorted(test_meta["language"].unique()):
        mask = test_meta["language"].eq(lang).to_numpy()
        if mask.sum() == 0:
            continue
        p, r, f, _ = precision_recall_fscore_support(
            [y_test[i] for i in range(len(y_test)) if mask[i]],
            [predictions[i] for i in range(len(predictions)) if mask[i]],
            average="weighted", zero_division=0
        )
        language_metrics[lang] = {
            "samples": int(mask.sum()),
            "accuracy": float(accuracy_score(
                [y_test[i] for i in range(len(y_test)) if mask[i]],
                [predictions[i] for i in range(len(predictions)) if mask[i]]
            )),
            "precision": float(p), "recall": float(r), "f1": float(f)
        }
    results["language_metrics"] = language_metrics

    joblib.dump(
        {"vectorizer": vectorizer, "model": model},
        MODEL_DIR / "multilingual_classifier.joblib"
    )
    (OUTPUT_DIR / "evaluation.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, predictions, labels=labels)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    # EDA charts from cleaned data
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="language", order=sorted(df["language"].unique()))
    plt.title("Samples by Language")
    plt.xlabel("Language code")
    plt.ylabel("Number of samples")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "language_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 5))
    order = df["category"].value_counts().index
    sns.countplot(data=df, y="category", order=order)
    plt.title("Samples by Category")
    plt.xlabel("Number of samples")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_distribution.png", dpi=180)
    plt.close()

    print("\n=== Overall test results ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("\n=== Language-wise results ===")
    for lang, metrics in language_metrics.items():
        print(lang, metrics)
    print("\nSaved model to models/multilingual_classifier.joblib")
    print("Saved evaluation and charts in outputs/")

if __name__ == "__main__":
    main()
