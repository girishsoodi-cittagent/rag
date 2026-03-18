# 🔧 Air Compressor Maintenance Chatbot (RAG-based)

This project is an AI-powered assistant designed to help with air compressor maintenance. It uses **Retrieval-Augmented Generation (RAG)** to provide accurate, context-aware answers based on official maintenance manuals.

## 🚀 Key Features
*   **PDF Knowledge Base**: Powered by technical manuals (e.g., `zabatt-compressor-maintenance.pdf`).
*   **Gemma-2b-it**: Built on Google's lightweight Gemma model.
*   **Fast Retrieval**: Uses ChromaDB and Sentence-Transformers for vector search.
*   **Modern UI**: Clean, interactive interface built with Streamlit.

## 🛠️ Setup & Installation

### 1. Prerequisites
*   **Python 3.8+**
*   **Hugging Face Account**: You'll need an [Access Token](https://huggingface.co/settings/tokens).
*   **Model Access**: Agree to the terms on the [google/gemma-2b-it](https://huggingface.co/google/gemma-2b-it) page.

### 2. Environment Setup
1.  **Activate Virtual Environment**:
    ```powershell
    .\venv\Scripts\activate
    ```
2.  **Install Dependencies**:
    ```powershell
    pip install streamlit langchain-huggingface chromadb pypdf torch python-dotenv
    ```

### 3. Data Ingestion
Process the PDF manual into the vector database:
```powershell
python ingest.py
```

### 4. Running the App
Start the Streamlit interface:
```powershell
streamlit run app.py
```

## 📁 Project Structure
*   `app.py`: Main Streamlit application UI.
*   `rag_logic.py`: Core logic for model loading and RAG chain orchestration.
*   `ingest.py`: Script to process PDFs/Markdown into ChromaDB.
*   `knowledge_base/`: Directory containing source manuals.
*   `chroma_db/`: Persisted vector database.

## 🎯 Example Questions
*   "What should I check every 3,000 hours of operation?"
*   "How should the scavenger line be cut and positioned?"
*   "What type of lubricant is recommended?"
*   "How do I troubleshoot decreased discharge pressure?"

---
**Powered by Google Gemma and LangChain.**
