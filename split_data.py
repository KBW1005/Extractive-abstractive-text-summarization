
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/processed/cleaned_articles.csv")

labelled = df.head(30).copy()
additional = df.iloc[30:].copy()

validation, test = train_test_split(
    labelled,
    test_size=20,
    random_state=42
)

validation.to_csv("data/processed/validation.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)
additional.to_csv("data/processed/additional.csv", index=False)

print("Data splitting completed!")
