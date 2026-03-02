"""
build_vectordb.py — one time-script to build the file-persistent ChromaDB
from data/travel_data.csv using OpenAI embeddings.

Run from the 05_src directory:
    python -m assignment_chat.build_vectordb

"""
import os
import pandas as pd
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from dotenv import load_dotenv

load_dotenv(".env")
load_dotenv(".secrets")


GATEWAY_URL = 'https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/prod/openai/v1'

# ChromaDB v1.5.0 requires api_key_env_var
os.environ.setdefault("OPENAI_API_KEY", "any value")

# Resolve paths relative to this file so the script works from any directory
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(_HERE, "data", "travel_data.csv")
CHROMA_PATH = os.path.join(_HERE, "chroma_db")
COLLECTION_NAME = "travel_tips"


def build():
    
    print(f"Reading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows.")

    
    ids = [str(row["id"]) for _, row in df.iterrows()]
    documents = [str(row["content"]) for _, row in df.iterrows()]
    metadatas = [
        {
            "destination": str(row["destination"]),
            "country": str(row["country"]),
            "region": str(row["region"]),
            "category": str(row["category"]),
        }
        for _, row in df.iterrows()
    ]

    # Set up the embedding function 
    embedding_function = OpenAIEmbeddingFunction(
        api_key_env_var="OPENAI_API_KEY",
        model_name="text-embedding-3-small",
        api_base=GATEWAY_URL,
        default_headers={"x-api-key": os.getenv('API_GATEWAY_KEY')},
    )

    # Create the ChromaDB client with file persistence 
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Delete existing collection to allow a clean rebuild
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection '{COLLECTION_NAME}'.")
    except Exception:
        pass

    # Create the collection with the embedding function
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    # Add documents in batches 
    batch_size = 50
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i : i + batch_size],
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )
        print(f"Embedded rows {i + 1}–{min(i + batch_size, len(ids))}.")

    print(f"Done. ChromaDB persisted at: {CHROMA_PATH}")
    print(f"Collection '{COLLECTION_NAME}' contains {collection.count()} entries.")


if __name__ == "__main__":
    build()
