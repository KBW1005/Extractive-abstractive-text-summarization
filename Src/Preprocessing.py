import re

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
import re

def clean_text(text):
    if not isinstance(text, str):
        return ""

    # Remove extra spaces and line breaks
    text = re.sub(r'\s+', ' ', text)

    # Remove duplicate paragraphs
    paragraphs = text.split(". ")
    unique_paragraphs = list(dict.fromkeys(paragraphs))
    text = ". ".join(unique_paragraphs)

    return text.strip()
