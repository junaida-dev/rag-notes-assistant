# Notes Assistant (RAG)

A question-answering app that searches my own notes and answers from them.
It runs completely locally and needs no API key.

## How it works
1. `ingest.py` splits the notes in `docs/` into chunks and stores their embeddings in Chroma.
2. `rag.py` embeds a question, finds the closest chunks, and asks a local LLM to answer from them.
3. If no chunk is close enough, it replies "I don't know based on the notes."

## Requirements
- Python 3.10 or newer
- [Ollama](https://ollama.com), running locally

## Setup
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

## Run
```bash
python ingest.py   # build the database (run once, or after changing the notes)
python ask.py      # ask questions
```

## Notes
- `nomic-embed-text` needs the `search_query:` and `search_document:` prefixes, which the code adds.
- The distance cutoff in `rag.py` was chosen from my own test questions (`eval.py`).