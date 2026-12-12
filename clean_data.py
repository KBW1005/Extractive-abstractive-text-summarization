
import pandas as pd
from src.preprocessing import clean_text

df = pd.read_csv("data/raw/articles.csv")

df["article"] = df["article"].apply(clean_text)
df["reference_summary"] = df["reference_summary"].apply(clean_text)

df = df.dropna()
df = df[df["article"].str.len() > 100]
df = df.drop_duplicates(subset=["article"])

df.to_csv("data/processed/cleaned_articles.csv", index=False)

print("Cleaning completed!")
print("Articles remaining:", len(df))
