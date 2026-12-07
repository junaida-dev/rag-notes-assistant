import chromadb
import ollama


EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"
MAX_DISTANCE = 0.36 
WINDOW = 0.10    # chunks farther than this are ignored
N_RESULTS = 4           # how many chunks to fetch before filtering

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(
    name="notes_nomic", metadata={"hnsw:space": "cosine"}
)

SYSTEM_PROMPT = """You answer questions using ONLY the context provided.
If the context does not contain the answer, reply exactly: I don't know based on the notes.
Do not use outside knowledge. Keep answers short and clear."""


def retrieve(question, n_results=N_RESULTS):#here the question is converted to embeddings and then the embeddings are used to query the chromadb database to find the most relevant answers to the question. here we get maximum of n results from the database and then the results are filtered based on the distance between the question and the chunks 
    q_vec = ollama.embed(model=EMBED_MODEL, input=f"search_query: {question}")["embeddings"]
    result = collection.query(query_embeddings=q_vec, n_results=n_results)
    return [
        {"text": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def build_prompt(question, chunks):#building the prompt from the question which contains the context with the file name and the text from the chunks are usedto form the final context for the question.then based on the context the answer is generated.
    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)#it gets the text from the chunks and the source of the chunk and then joins them together to form a context for the question. The context is then used to answer the question.
    return f"Context:\n{context}\n\nQuestion: {question}"


def answer(question):
    all_chunks = retrieve(question)
    chunks = [c for c in all_chunks if c["distance"] < MAX_DISTANCE]

    if chunks:
        best = chunks[0]["distance"]
        chunks = [c for c in chunks if c["distance"] <= best + WINDOW]

    if not chunks:
        return "I don't know based on the notes.", all_chunks, []

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
        options={"temperature": 0},
    )
    return response["message"]["content"], all_chunks, chunks