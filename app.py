import streamlit as st
from rag_pipeline import load_chain

st.set_page_config(page_title="Medical RAG Bot", layout="wide")

st.title("🩺 Medical RAG Chatbot")

# Load RAG chain once
if "chain" not in st.session_state:
    st.session_state.chain = load_chain()

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show previous messages (VERTICAL EXPANDING)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input (like ChatGPT)
user_input = st.chat_input("Describe your symptoms...")

if user_input:

    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.write(user_input)

    # Get RAG response
    response = st.session_state.chain.run(user_input)

    # Show assistant message
    with st.chat_message("assistant"):
        st.write(response)

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )
