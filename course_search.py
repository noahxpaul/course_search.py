from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Course summary sentences (at least 10)
sentences = [
    "Python uses indentation to define code blocks instead of braces.",
    "Functions in Python are defined using the def keyword.",
    "FastAPI automatically validates request data using Pydantic models.",
    "REST APIs use HTTP methods like GET, POST, PUT, and DELETE.",
    "JSON is the standard format for exchanging data between client and server.",
    "Pydantic schemas define the structure and validation rules for data.",
    "Error handling in APIs helps return clear and consistent responses.",
    "Databases store persistent application data and can be queried using SQL.",
    "Embeddings convert text into numerical vectors that capture meaning.",
    "Semantic search finds results based on meaning rather than exact keywords.",
    "Streamlit allows you to quickly build interactive data apps in Python.",
    "Session state in Streamlit helps persist data across reruns of the app."
]

# 3. Pre-embed all sentences
sentence_embeddings = model.encode(sentences)

print("\nCourse Semantic Search Ready (type 'quit' to exit)\n")

# 4. Interactive search loop
while True:
    query = input("Search (or 'quit'): ").strip()

    if query.lower() == "quit":
        break

    # Embed query
    query_embedding = model.encode([query])

    # Compute similarities
    similarities = cosine_similarity(query_embedding, sentence_embeddings)[0]

    # Get top 3 results
    top_indices = np.argsort(similarities)[::-1][:3]

    print("\nTop 3 results:\n")
    for i in top_indices:
        print(f"  [{similarities[i]:.4f}] {sentences[i]}")
    print()