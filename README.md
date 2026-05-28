# RAG Agent with Ollama & LangChain

This repository demonstrates a simple Retrieval‑Augmented Generation (RAG) pipeline that:

1. **Scrapes** a blog post using `WebScraper`.
2. **Splits** the page into chunks.
3. **Embeds** the chunks with an Ollama embedding model.
4. Stores the embeddings in a Chroma vector store.
5. Exposes a **LangChain agent** that can call a `retrieve_context` tool to fetch relevant chunks when answering user queries.

---

## Prerequisites

* **Python 3.10+** (the project uses a virtual environment located at `.venv`).
* **Ollama** installed and running locally. Install it from https://ollama.com and start the server:

```bash
ollama serve   # runs on http://localhost:11434 by default
```

* Pull the LLM you want to use, e.g. `llama3`:

```bash
ollama pull llama3
```

* Pull an embedding model (the example uses `nomic-embed-text`):

```bash
ollama pull nomic-embed-text
```

## Installation

```bash
git clone <repo-url>
cd "RAG Agent"
python -m venv .venv
.venv\Scripts\activate   # on Windows PowerShell
pip install -r requirements.txt   # or install the needed packages manually
pip install "langchain[all]" langchain-ollama chromadb
```

## How the code works

* **`load.py`** – contains `WebScraper` that fetches a page and returns a `Document`.
* **`rag_setup.py`** – creates the embedding function (`OllamaEmbeddings`) and the two vector stores:
	* `vector_store` – in‑memory store used for quick tests.
	* `vector_store_cloud` – persisted Chroma store that survives restarts.
* **`rag.py`** – defines the `retrieve_context` tool that the agent can call.
* **`main.py`** – orchestrates the pipeline and builds the LangChain agent.

## Adding the Ollama LLM to the agent

Edit **`main.py`** (or create a new helper) to import the Ollama chat wrapper and pass it to `create_agent`:

```python
from langchain_ollama import OllamaChat

# Initialise the Ollama LLM – replace "llama3" with any model you have pulled
model = OllamaChat(model="llama3")

# Build the agent – `tools` already contains `retrieve_context`
agent = create_agent(model, tools, system_prompt=prompt)
```

The rest of the script stays unchanged. When you run the program you will see the number of document splits, the IDs of the stored vectors, and then you can interact with the agent (e.g. via a REPL or a simple CLI loop).

## Running the demo

```bash
python main.py
```

You should see output similar to:

```
Total characters: 43047
Total splits: 63
['id1', 'id2', 'id3', ...]
```

Now you can extend the script with a loop that reads user queries and calls `agent.invoke({"input": query})` to get answers that incorporate the retrieved context.

---

## Troubleshooting

* **`unauthorized (401)`** – Make sure the Ollama server you are contacting is the local one (`http://localhost:11434`). If you are using a remote Ollama instance, set the environment variable `OLLAMA_HOST` and, if required, `OLLAMA_API_KEY`.
* **`TypeError: argument 'name' ... NoneType`** – Ensure `COLLECTION_NAME` in `rag_setup.py` is a non‑empty string, e.g. `COLLECTION_NAME = "rag_collection"`.
* **Model not found** – Run `ollama list` to see which models are available and pull any missing ones with `ollama pull <model>`.


Enjoy building your own Ollama‑powered agents!
