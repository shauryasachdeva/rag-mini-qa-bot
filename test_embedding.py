from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The Pro plan costs $6 per month.",
    "How much does the Pro plan cost?",
    "I forgot my password."
]

embeddings = model.encode(sentences)

for sentence, embedding in zip(sentences, embeddings):
    print(sentence)
    print("Vector size:", len(embedding))
    print()