import os
import sys

project_path = os.path.dirname(os.path.abspath(__file__))
if project_path not in sys.path:
    sys.path.append(project_path)
import streamlit as st
from Src.extractive import extractive_summary
from Src.abstractive import Summarizer
import time

st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝"
)

st.title("AI Text Summarisation Tool")

st.write(
    "Compare Extractive and Abstractive Summarisation"
)

article = st.text_area(
    "Enter your article",
    height=250
)

model_name = st.selectbox(
    "Select Model",
    ["TextRank", "BART", "Pegasus"]
)

summary_length = st.slider(
    "Summary Length (tokens)",
    50, 200, 120
)

if st.button("Generate Summary"):

    if not article.strip():
        st.warning("Please enter an article.")

    else:
        start = time.time()

        with st.spinner("Generating summary..."):

            if model_name == "TextRank":
                summary = extractive_summary(article, 5)

            else:
                model = load_model(model_name)
                summary = model.generate_long(
                    article,
                    max_length=summary_length
                )

        elapsed = time.time() - start

        st.subheader("Generated Summary")
        st.write(summary)

        st.success(
            f"Processing time: {elapsed:.2f} seconds"
        )


@st.cache_resource
def load_model(model_name):
    return Summarizer(model_name)
