import streamlit as st
import os
from rag_logic import get_rag_chain
from dotenv import load_dotenv

load_dotenv()

# Page configuration
st.set_page_config(page_title="Air Compressor Expert", page_icon="🔧", layout="wide")

st.title("🔧 Air Compressor Maintenance Chatbot")
st.markdown("""
Welcome! I am your AI assistant for air compressor maintenance. I use the **Gemma-2b** model 
and RAG to provide accurate answers based on the maintenance guide.
""")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    hf_token = st.text_input("Hugging Face Token", type="password", value=os.getenv("HF_TOKEN", ""))
    if not hf_token:
        st.warning("Please enter your Hugging Face token to start.")
        st.info("You can get one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)")
    
    st.divider()
    st.markdown("### How to use:")
    st.markdown("1. Enter your HF Token.\n2. Ask about daily, weekly, or annual maintenance.\n3. Get expert advice!")

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize RAG Chain
if "rag_chain" not in st.session_state and hf_token:
    try:
        with st.spinner("Loading Gemma model... This may take a minute."):
            st.session_state.rag_chain = get_rag_chain(hf_token)
            st.success("Model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")

# Display Chat Messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask a maintenance question..."):
    if not hf_token:
        st.error("Please provide a Hugging Face token in the sidebar.")
    elif "rag_chain" not in st.session_state:
        st.error("Model not loaded. Please check your token and try again.")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.rag_chain.invoke(prompt)
                    answer = response["result"]
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")

# Footer
st.divider()
st.caption("Powered by Google Gemma-2b and LangChain. Local RAG Implementation.")
