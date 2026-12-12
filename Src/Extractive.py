
import re

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer
import nltk

for pkg in ["punkt", "punkt_tab", "stopwords"]:
    nltk.download(pkg, quiet=True)

def extractive_summary(text, sentence_count=5):

    parser = PlaintextParser.from_string(
        text,
        Tokenizer("english")
    )

    summarizer = TextRankSummarizer()

    summary = summarizer(
        parser.document,
        sentence_count
    )

    return " ".join(str(sentence) for sentence in summary)
