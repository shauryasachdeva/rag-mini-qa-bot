# Nimbus RAG Assistant

A small RAG-based Q&A app built with Python and Streamlit.

You can put documents in the `docs/` folder and ask questions about them. The app finds the most relevant parts of the documents and gives them to Gemini to generate the answer.

## How it works

- Reads the files from `docs/`
- Splits them into 150-word chunks
- Creates embeddings with `all-MiniLM-L6-v2`
- Finds the 3 closest chunks to the question using NumPy
- Sends those chunks to Gemini along with the question
- Shows the answer and the sources that were used

If the information isn't in the documents, the model is instructed to say that it couldn't find it rather than making something up.

## Tech

- Python
- Streamlit
- Gemini API
- Sentence Transformers
- NumPy

## Project structure

```text
rag-mini-qa-bot/
├── app.py
├── docs/
│   ├── getting_started.md
│   ├── pricing.md
│   └── troubleshooting.md
├── test_embedding.py
├── test_llm.py
├── .gitignore
└── README.md