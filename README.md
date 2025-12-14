🏥 Diabetes RAG Chatbot (Local AI)

A privacy-focused, offline AI chatbot specialized in diabetes medical inquiries. This project leverages Retrieval-Augmented Generation (RAG) to provide accurate, context-aware answers using a local LLM (Llama 3.2) and optimized Arabic embeddings (AraBert).

The system runs entirely locally on standard hardware (CPU-friendly), ensuring data privacy and zero cloud dependency.

✨ Features

🚀 RAG Architecture: Combines vector search with generative AI for grounded, hallucination-free responses.

🔒 100% Local & Private: No API keys required. Runs offline using Ollama and ChromaDB.

🧠 Arabic NLP Optimized: Utilizes GATE-AraBert-v1 embeddings for superior understanding of Arabic medical text.

⚡ Hardware Efficient: Optimized for consumer hardware (CPU/8GB RAM) using Llama 3.2 (1B/3B) with managed context windows.

🌐 Dual Interface: Includes both a Command Line Interface (CLI) and a modern Web UI (FastAPI + HTML/Tailwind).

🛠️ Tech Stack

Orchestration: LlamaIndex

LLM: Llama 3.2 (via Ollama)

Vector Database: ChromaDB

Embeddings: HuggingFace (Omartificial-Intelligence-Space/GATE-AraBert-v1)

Backend API: FastAPI & Uvicorn

Frontend: HTML5, TailwindCSS

📋 Prerequisites

Before running the project, ensure you have the following installed:

Python 3.10+

Ollama: Download here

Llama 3.2 Model:

ollama pull llama3.2:1b


⚙️ Installation

Clone the repository:

git clone https://github.com/your-username/diabetes-rag-chatbot.git
cd diabetes-rag-chatbot


Create a Virtual Environment:

# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate


Install Dependencies:

pip install -r requirements.txt


🚀 Usage

1. Data Ingestion (Build the Brain)

First, you need to process the medical text file (data.txt) and store it in the vector database.

python ingest.py


Wait until you see the success message.

2. Run Chatbot (CLI Mode)

To chat directly in your terminal:

python chat.py


3. Run Web Interface (Full App)

To start the backend API and use the modern web UI:

Start the server:

uvicorn api:app --reload


Open index.html in your browser.

📂 Project Structure

diabetes-rag-chatbot/
├── api.py              # FastAPI Backend Server
├── chat.py             # CLI Chat Script
├── ingest.py           # Data Processing & Vectorization Script
├── index.html          # Frontend Web Interface
├── data.txt            # Medical Knowledge Base (Source Data)
├── requirements.txt    # Python Dependencies
└── README.md           # Project Documentation


⚠️ Medical Disclaimer

This AI chatbot is for educational and demonstrative purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.

📄 License

This project is open-source and available under the MIT License.