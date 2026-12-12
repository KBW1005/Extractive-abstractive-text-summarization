
 import pandas as pd
from src.extractive import extractive_summary
from src.abstractive import Summarizer
from src.evaluation import evaluate_summary

df = pd.read_csv("data/processed/test.csv")

bart = Summarizer("BART")
pegasus = Summarizer("Pegasus")

results = []

for _, row in df.iterrows():

    article = row["article"]
    reference = row["reference_summary"]

    predictions = {
        "TextRank": extractive_summary(article),
        "BART": bart.generate_long(article),
        "Pegasus": pegasus.generate_long(article)
    }

    for model, summary in predictions.items():

        scores = evaluate_summary(reference, summary)

        results.append({
            "model": model,
            **scores
        })

result_df = pd.DataFrame(results)

print(result_df.groupby("model").mean(numeric_only=True))

result_df.to_csv(
    "data/processed/evaluation_results.csv",
    index=False
)
