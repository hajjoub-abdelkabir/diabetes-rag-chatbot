import os
import torch
import shutil
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb

# --- CONFIGURATION ---
DATA_PATH = "data.txt"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "diabetes_collection"
EMBEDDING_MODEL_NAME = "Omartificial-Intelligence-Space/GATE-AraBert-v1"

def main():
    """
    Main ingestion function to process data and create Vector Embeddings.
    """
    
    # 1. Setup Device (GPU support check)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")

    # 2. Check if data exists
    if not os.path.exists(DATA_PATH):
        print(f"❌ Error: Data file '{DATA_PATH}' not found.")
        return

    # 3. Initialize Embedding Model (AraBert)
    # We use a specific Arabic model for better semantic understanding of the medical text.
    print("⏳ Loading Embedding Model (AraBert)...")
    try:
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=EMBEDDING_MODEL_NAME,
            device=device,
            trust_remote_code=True
        )
    except Exception as e:
        print(f"❌ Failed to load embedding model: {e}")
        return

    # 4. Setup Vector Database (ChromaDB)
    # PersistentClient ensures data is saved to disk and survives restarts.
    print(f"⏳ Setting up ChromaDB at '{DB_PATH}'...")
    try:
        db_client = chromadb.PersistentClient(path=DB_PATH)
        chroma_collection = db_client.get_or_create_collection(COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
    except Exception as e:
        print(f"❌ Failed to initialize ChromaDB: {e}")
        return

    # 5. Load and Process Data
    print("⏳ Reading and processing documents...")
    documents = SimpleDirectoryReader(input_files=[DATA_PATH]).load_data()
    print(f"✅ Loaded {len(documents)} document(s).")

    # 6. Indexing (The heavy lifting)
    # This step chunks the text, creates embeddings, and stores them.
    print("⏳ Creating Vector Index (this may take a moment)...")
    try:
        VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context,
            show_progress=True
        )
        print("🎉 Success! Data ingested and index saved.")
    except Exception as e:
        print(f"❌ Error during indexing: {e}")

if __name__ == "__main__":
    main()