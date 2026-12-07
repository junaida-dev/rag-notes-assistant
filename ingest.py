from pathlib import Path
import chromadb
import ollama

EMBED_MODEL = "nomic-embed-text"#this is the embbedding model used to convert text into vector representations
DOCS_DIR = Path("docs") # this is where the text files are stored

client = chromadb.PersistentClient(path="chroma_db")#chromadb is the the vector databse where we store the chunks of the text files and their embeddings. PersistentClient is used to create a persistent database that can be accessed later.
collection = client.get_or_create_collection(
    name="notes_nomic",
    metadata={"hnsw:space": "cosine"},   # distance: 0 = identical, bigger = less similar
)#this is created to store the chunks of the etxt files and their embeddings. the metadata specifies that we are using cosine similarity to measure the distn=ance between the words. the words with simsilar meanings will have smaller distance while chunks with different meanings will  have larger distance.

def chunk_text(text, max_chars=300):#this function is used to chunk the text and the maximum character of each chunk is 600 characters.The text is split as paragraphs.
    """Split text at paragraph boundaries into chunks of up to max_chars."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for p in paragraphs:
        if current and len(current) + len(p) > max_chars:
            chunks.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}".strip()
    if current:
        chunks.append(current)
    return chunks


def embed(texts):
    """Embed documents. nomic-embed-text needs the 'search_document: ' label."""
    labeled = [f"search_document: {t}" for t in texts]
    response = ollama.embed(model=EMBED_MODEL, input=labeled)
    return response["embeddings"]

ids, documents, metadatas = [], [], []#here ids is the list of id's given to the chunks of the text files,documents contain the chunks of the text files and metadata is used to store the details of the file name of the text file from which the chunk was created
files = sorted(DOCS_DIR.glob("*.txt"))

for path in files:# here we are reading the text files from the docs directory and chunking them into smaller chunks of 600 characters each. The ids, documents and metadatas lists are populated with the chunked text and their corresponding metadata.
    text = path.read_text(encoding="utf-8")
    for i, chunk in enumerate(chunk_text(text)):
        ids.append(f"{path.stem}-{i}")
        documents.append(chunk)
        metadatas.append({"source": path.name})

# embed in small batches
embeddings = []
for start in range(0, len(documents), 16):
    embeddings.extend(embed(documents[start:start + 16]))#here we are appending the embeddings of the chunks of the text files to the embeddings list in batches of 16 chunks at a time.

collection.upsert(
    ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
)# here we are upserting the ids, documents, embeddings and metadatas to the collection in the chromadb database. Upsert means that if the id already exists in the collection, it will update 
print(f"Stored {len(documents)} chunks from {len(files)} files")#upserting means when we add new ids,chunks and metadata when we run ingets.py the chromadb just gets updtaed,now if we amke any changes to the docs and run ingest.py again the ids get replaced with the chunk from the new docs and the chromadb gets updated with the new chunks and metadata. This is useful when we want to update the chunks of the text files in the chromadb database.