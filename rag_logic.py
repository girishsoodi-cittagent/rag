import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from dotenv import load_dotenv

# Load environment variables (for HF_TOKEN)
load_dotenv()

# Configuration
CHROMA_PATH = "chroma_db"
MODEL_ID = "google/gemma-2b-it"

def get_rag_chain(hf_token=None):
    # Set token if provided
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    
    # 1. Initialize Embeddings (must match ingest.py)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 2. Load Vector Store
    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError(f"Vector store not found at {CHROMA_PATH}. Run ingest.py first.")
    
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    # 3. Initialize Gemma Model
    print(f"Loading model {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        token=hf_token,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95
    )
    
    llm = HuggingFacePipeline(pipeline=pipe)
    
    # 4. Define Prompt Template
    template = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer. 
    Keep the answer concise and professional.

    {context}

    Question: {question}
    Helpful Answer:"""
    
    QA_CHAIN_PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template=template,
    )
    
    # 5. Create RAG Chain
    rag_chain = RetrievalQA.from_chain_type(
        llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    
    return rag_chain

if __name__ == "__main__":
    # Test call (requires HF_TOKEN in .env or as env var)
    token = os.getenv("HF_TOKEN")
    if not token:
        print("Error: HF_TOKEN not found in environment.")
    else:
        chain = get_rag_chain(token)
        query = "How often should I change the air compressor oil?"
        print(f"Query: {query}")
        result = chain.invoke(query)
        print(f"Answer: {result['result']}")
