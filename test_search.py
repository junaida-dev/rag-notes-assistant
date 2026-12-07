import chromadb
import ollama

EMBED_MODEL = "nomic-embed-text"

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(
    name="notes_nomic", metadata={"hnsw:space": "cosine"}
)

while True:
    question = input("\nQuestion (or 'quit'): ")
    if question.strip().lower() == "quit":
        break

    q_vec = ollama.embed(model=EMBED_MODEL, input=f"search_query: {question}")["embeddings"]
    result = collection.query(query_embeddings=q_vec, n_results=3)

    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        print(f"\n[{meta['source']}]  distance: {dist:.3f}")
        print(doc)