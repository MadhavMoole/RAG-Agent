import os
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

load_dotenv()

# Retrieve configuration from environment variables with sensible defaults.
# These defaults allow the application to run locally without requiring the user
# to set every variable. They can still be overridden by setting the env vars.
API_KEY = os.getenv("CHROMA_DB_API_KEY", "")
PERSIST_DIRECTORY = os.getenv("CHROMA_DB_PERSIST_DIRECTORY", "./chroma_data")
COLLECTION_NAME = os.getenv("CHROMA_DB_COLLECTION_NAME", "default_collection")
DATABASE = os.getenv("CHROMA_DB_NAME", "default_db")
HOST = os.getenv("CHROMA_DB_HOST", "")
TENANT = os.getenv("CHROMA_DB_TENANT", "")

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:8b",
    dimensions=1024,
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIRECTORY,
)

vector_store_cloud = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    chroma_cloud_api_key=API_KEY,
    tenant=TENANT,
    database=DATABASE,
)