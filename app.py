import os
import streamlit as st
from google import genai
from sentence_transformers import SentenceTransformer
import numpy as np

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

model = SentenceTransformer("all-MiniLM-L6-v2")

docs = []

for filename in os.listdir("docs"):
    path = os.path.join("docs", filename)

    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        docs.append({
            "source": filename,
            "text": text
        })

chunks = []

for doc in docs:
    words = doc["text"].split()

    for i in range(0, len(words), 150):
        chunk = " ".join(words[i:i + 150])

        if chunk:
            chunks.append({
                "source": doc["source"],
                "text": chunk
            })

embeddings = model.encode(
    [chunk["text"] for chunk in chunks],
    normalize_embeddings=True
)


def search(query, k=3):
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = np.dot(embeddings, query_embedding)
    indices = np.argsort(scores)[::-1][:k]

    results = []

    for index in indices:
        results.append({
            "source": chunks[index]["source"],
            "text": chunks[index]["text"],
            "score": float(scores[index])
        })

    return results


def answer_question(question, history):
    results = search(question)

    context = "\n\n".join(
        f"Source: {result['source']}\n{result['text']}"
        for result in results
    )

    conversation = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history
    )

    prompt = f"""
Answer the question using only the provided documents.

If the answer is not in the documents, say:
"I couldn't find that information in the provided documents."

Do not invent information.

Previous conversation:
{conversation}

Documents:
{context}

Question:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    return response.text, results


st.title("Nimbus RAG Assistant")
st.write("Ask questions about the provided documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message["role"] == "assistant" and "sources" in message:
            with st.expander("Sources"):
                for i, result in enumerate(message["sources"], 1):
                    with st.expander(f"{i}. {result['source']}"):
                        st.write(result["text"])


question = st.chat_input("Ask a question")


if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        answer, results = answer_question(
            question,
            st.session_state.messages[:-1]
        )

        st.write(answer)

        with st.expander("Sources"):
            for i, result in enumerate(results, 1):
                with st.expander(f"{i}. {result['source']}"):
                    st.write(result["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": results
    })