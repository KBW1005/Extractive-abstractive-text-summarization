import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAMES = {
    "BART": "facebook/bart-large-cnn",
    "Pegasus": "google/pegasus-cnn_dailymail"
}

class Summarizer:

    def __init__(self, model_name="BART"):
        self.device = "cpu"

        model_path = MODEL_NAMES[model_name]

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path
        )

        self.model.to(self.device)
        self.model.eval()

    def generate(self, text, max_length=120, num_beams=4):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=900
        )

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=30,
                num_beams=num_beams,
                early_stopping=True
            )

        return self.tokenizer.decode(
            output[0],
            skip_special_tokens=True
        )

    
    def generate_long(self, text, max_length=150, num_beams=4):

        # Tokenize entire article
        tokens = self.tokenizer.encode(
            text,
            add_special_tokens=False
        )

        chunk_size = 900
        overlap = 100
        chunks = []

        # Create overlapping chunks
        start = 0

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]

            chunks.append(
                self.tokenizer.decode(
                    chunk_tokens,
                    skip_special_tokens=True
                )
            )

            if end == len(tokens):
                break

            start = end - overlap

        # Summarize each chunk
        partial_summaries = [
            self.generate(chunk, max_length=100, num_beams=num_beams)
            for chunk in chunks
        ]

        # Merge and summarize partial summaries
        merged_text = " ".join(partial_summaries)

        return self.generate(
            merged_text,
            max_length=max_length,
            num_beams=num_beams
        )
