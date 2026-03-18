import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import shutil

# Configuration
GUIDE_PATH = "knowledge_base/zabatt-compressor-maintenance.pdf"
CHROMA_PATH = "chroma_db"

def ingest():
    if not os.path.exists(GUIDE_PATH):
        print(f"Error: {GUIDE_PATH} not found.")
        return

    # Clear existing vector store to avoid mixing data
    if os.path.exists(CHROMA_PATH):
        print(f"Clearing existing vector store at {CHROMA_PATH}...")
        shutil.rmtree(CHROMA_PATH)

    print(f"Loading PDF guide: {GUIDE_PATH}...")
    loader = PyPDFLoader(GUIDE_PATH)
    docs = loader.load()

    print("Splitting documents...")
    # Use RecursiveCharacterTextSplitter for PDF content
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        add_start_index=True
    )
    splits = text_splitter.split_documents(docs)

    print(f"Created {len(splits)} chunks.")

    # Initialize embeddings
    print("Initializing embedding model (sentence-transformers)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create and persist vector store
    print("Creating vector store...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    
    print(f"Ingestion complete. Vector store saved to {CHROMA_PATH}.")

if __name__ == "__main__":
    ingest()
