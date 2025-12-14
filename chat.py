import sys
import torch
import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# --- CONFIGURATION ---
DB_PATH = "./chroma_db"
COLLECTION_NAME = "diabetes_collection"
EMBEDDING_MODEL_NAME = "Omartificial-Intelligence-Space/GATE-AraBert-v1"
LLM_MODEL_NAME = "llama3.2:1b"
TIMEOUT = 360.0
CONTEXT_WINDOW = 1500  # Limited to prevent RAM overflow on local machines

# System prompt to enforce medical persona and prevent hallucinations
SYSTEM_PROMPT = (
    "أنت مساعد طبي ذكي متخصص في مرض السكري. "
    "مهمتك هي الإجابة على أسئلة المستخدم بدقة بناءً على المعلومات المقدمة في السياق فقط. "
    "إذا كانت الإجابة غير موجودة في السياق، قل 'لا تتوفر لدي هذه المعلومة في الملف الطبي الحالي'. "
    "لا تختلق إجابات من عندك. "
    "تحدث دائماً باللغة العربية وبأسلوب مهني ومفيد."
)

def main():
    # 1. Setup Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Initializing Chatbot on {device}...")

    # 2. Initialize Models
    print("⏳ Loading Models...")
    
    # Embedding Model (Must match ingest.py)
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL_NAME,
        device=device,
        trust_remote_code=True
    )

    # LLM (Llama 3.2 Lite)
    # Using 'additional_kwargs' to limit context window for memory optimization
    Settings.llm = Ollama(
        model=LLM_MODEL_NAME, 
        request_timeout=TIMEOUT,
        additional_kwargs={"num_ctx": CONTEXT_WINDOW}
    )

    # 3. Connect to Database
    print("⏳ Connecting to Vector Database...")
    try:
        db_client = chromadb.PersistentClient(path=DB_PATH)
        chroma_collection = db_client.get_collection(COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # Load index from stored vectors (no re-ingestion needed)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=Settings.embed_model
        )
    except Exception as e:
        print(f"❌ Error: Could not connect to database at {DB_PATH}.")
        print(f"Details: {e}")
        print("Tip: Did you run 'ingest.py' first?")
        sys.exit(1)

    # 4. Create Query Engine
    # similarity_top_k=3 ensures we retrieve enough context without overwhelming the LLM
    chat_engine = index.as_query_engine(
        similarity_top_k=3,
        llm=Settings.llm,
        system_prompt=SYSTEM_PROMPT
    )

    print("\n" + "="*60)
    print(f"🤖 Diabetes AI Assistant ({LLM_MODEL_NAME}) is Ready!")
    print("Type 'exit', 'quit', or 'q' to stop.")
    print("="*60 + "\n")

    # 5. Chat Loop
    while True:
        try:
            user_input = input("\n🗣️ Your Question (سؤالك): ").strip()
            
            if not user_input:
                continue
                
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("👋 Goodbye! Stay healthy.")
                break
            
            print("Thinking...")
            response = chat_engine.query(user_input)
            
            print(f"\n🤖 Answer:\n{response}\n")
            
            # Optional: Display sources for transparency
            print("-" * 20)
            print("📚 Source Context:")
            for node in response.source_nodes:
                print(f"- [Score: {node.score:.2f}] {node.node.get_content()[:100]}...")
            print("-" * 60)

        except KeyboardInterrupt:
            print("\n👋 Exiting...")
            break
        except Exception as e:
            print(f"❌ An error occurred: {e}")

if __name__ == "__main__":
    main()