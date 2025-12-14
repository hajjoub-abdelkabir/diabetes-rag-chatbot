import uvicorn
import torch
import chromadb
import traceback
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# --- CONFIGURATION ---
# Centralized settings for easy modification
DB_PATH = "./chroma_db"
COLLECTION_NAME = "diabetes_collection"
EMBEDDING_MODEL_NAME = "Omartificial-Intelligence-Space/GATE-AraBert-v1"
LLM_MODEL_NAME = "llama3.2:1b"
REQUEST_TIMEOUT = 360.0
CONTEXT_WINDOW = 1500  # Restrict context size to prevent RAM overflow on local machines

# Strict System Prompt to enforce medical accuracy and prevent hallucinations
SYSTEM_PROMPT = (
    "أنت مساعد طبي ذكي متخصص في مرض السكري. "
    "مهمتك هي الإجابة على أسئلة المستخدم بدقة بناءً على المعلومات المقدمة في السياق فقط. "
    "إذا كانت الإجابة غير موجودة في السياق، قل 'لا تتوفر لدي هذه المعلومة في الملف الطبي الحالي'. "
    "لا تختلق إجابات من عندك. "
    "تحدث دائماً باللغة العربية وبأسلوب مهني ومفيد."
)

# --- APP INITIALIZATION ---
app = FastAPI(
    title="Diabetes RAG Chatbot API",
    description="A local, privacy-focused AI API for medical QA using Llama 3.2",
    version="1.0.0"
)

# Enable CORS (Cross-Origin Resource Sharing) for the HTML Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (for development)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable to store the Chat Engine instance
chat_engine = None

# --- EVENTS ---

@app.on_event("startup")
async def startup_event():
    """
    Initializes models and database connection when the server starts.
    This runs once to load everything into memory.
    """
    global chat_engine
    try:
        # 1. Hardware Check
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🚀 Server starting on {device} (Optimized Mode)...")

        # 2. Load LLM (Llama 3.2)
        # We apply 'num_ctx' limit to save RAM usage.
        print(f"⏳ Loading LLM ({LLM_MODEL_NAME})...")
        Settings.llm = Ollama(
            model=LLM_MODEL_NAME, 
            request_timeout=REQUEST_TIMEOUT,
            additional_kwargs={"num_ctx": CONTEXT_WINDOW}
        )
        
        # 3. Load Embedding Model (AraBert)
        print(f"⏳ Loading Embeddings ({EMBEDDING_MODEL_NAME})...")
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=EMBEDDING_MODEL_NAME,
            device=device,
            trust_remote_code=True
        )

        # 4. Connect to Vector Database (ChromaDB)
        print(f"⏳ Connecting to ChromaDB at '{DB_PATH}'...")
        db_client = chromadb.PersistentClient(path=DB_PATH)
        chroma_collection = db_client.get_collection(COLLECTION_NAME)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # 5. Load Index
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=Settings.embed_model
        )

        # 6. Create Query Engine
        # similarity_top_k=3: Retrieves the top 3 most relevant chunks.
        chat_engine = index.as_query_engine(
            similarity_top_k=3,
            llm=Settings.llm,
            system_prompt=SYSTEM_PROMPT
        )
        print("✅ System is Ready! API is listening for requests.")
        
    except Exception as e:
        print("❌ CRITICAL ERROR DURING STARTUP:")
        traceback.print_exc()
        # Note: We don't exit here to allow debugging via the endpoint response if needed

# --- MODELS ---

class ChatRequest(BaseModel):
    message: str

# --- ENDPOINTS ---

@app.get("/")
async def root():
    return {"status": "online", "message": "Diabetes Chatbot API is running."}

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Main chat endpoint. Receives a message and returns the AI response + sources.
    """
    global chat_engine
    
    # Check if the engine loaded successfully
    if not chat_engine:
        raise HTTPException(
            status_code=503, 
            detail="System is initializing or failed to load. Check server logs."
        )
    
    try:
        print(f"📩 Received Query: {request.message}")
        
        # Query the RAG engine
        response = chat_engine.query(request.message)
        print("✅ Response Generated.")
        
        # Extract source texts for transparency
        sources = []
        for node in response.source_nodes:
            # Clean up newlines and grab the first 200 chars
            clean_text = node.node.get_content().replace("\n", " ")[:200]
            sources.append(clean_text + "...")
        
        return {
            "response": str(response),
            "sources": sources
        }

    except Exception as e:
        print("\n❌ Error generating response:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

# --- ENTRY POINT ---
if __name__ == "__main__":
    # Run the server with auto-reload enabled for development
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
