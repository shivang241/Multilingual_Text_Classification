from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocessing import clean_dataset

ROOT = Path(__file__).resolve().parent
data_path = ROOT / "data" / "multilingual_news.csv"
out = ROOT / "outputs"
out.mkdir(exist_ok=True)

if not data_path.exists():
    raise SystemExit("Add data/multilingual_news.csv first.")

df = clean_dataset(pd.read_csv(data_path))
print("Dataset shape:", df.shape)
print("\nLanguage counts:\n", df["language"].value_counts())
print("\nCategory counts:\n", df["category"].value_counts())
print("\nLanguage-category table:\n", pd.crosstab(df["language"], df["category"]))
df["character_count"] = df["text"].str.len()
print("\nText length summary:\n", df["character_count"].describe())

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="language", order=sorted(df.language.unique()))
plt.title("Distribution by language")
plt.tight_layout()
plt.savefig(out / "language_distribution.png", dpi=180)
plt.close()

plt.figure(figsize=(9, 5))
sns.countplot(data=df, y="category", order=df.category.value_counts().index)
plt.title("Distribution by category")
plt.tight_layout()
plt.savefig(out / "category_distribution.png", dpi=180)
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="language", y="character_count")
plt.title("Text length by language")
plt.tight_layout()
plt.savefig(out / "text_length_by_language.png", dpi=180)
plt.close()
print("\nEDA charts saved in outputs/.")
