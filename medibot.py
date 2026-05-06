import os
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# ── ENV 
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ── PAGE CONFIG 
st.set_page_config(
    page_title="MediBot - AI Medical Assistant",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 MediBot - AI Medical Assistant")
st.caption("Powered by LangChain + Groq (LLaMA3) | Memory Enabled")
st.divider()

# ── PROMPT TEMPLATE 
medical_prompt = PromptTemplate(
    input_variables=["history", "input"],
    template="""You are MediBot, an expert AI Medical Assistant.

Your domain covers:
- Symptoms & Disease Information
- Medication & Drug Info
- First Aid & Emergency Guidance
- Nutrition & Preventive Health
- Mental Health & Wellness
- Medical Terminology

Rules:
- Always recommend consulting a real doctor for serious issues.
- Give general info only, no specific prescriptions.
- Be clear, empathetic, and use simple language.
- If asked non-medical questions, politely redirect.
- Use conversation history for context-aware answers.

Conversation History:
{history}

Patient: {input}
MediBot:"""
)

# ── LLM + MEMORY + CHAIN (session state mein store) ───────
if "conversation" not in st.session_state:
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.7,
        groq_api_key=GROQ_API_KEY
    )

    memory = ConversationBufferMemory(
        memory_key="history",
        human_prefix="Patient",
        ai_prefix="MediBot",
        return_messages=False
    )

    st.session_state.conversation = ConversationChain(
        llm=llm,
        memory=memory,
        prompt=medical_prompt,
        verbose=False
    )

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── USER INPUT 
user_input = st.chat_input("Ask your health question...")

if user_input:
    # Show user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get response from LangChain chain
    with st.chat_message("assistant"):
        with st.spinner("MediBot is thinking..."):
            response = st.session_state.conversation.predict(input=user_input)
        st.markdown(response)

    st.session_state.chat_history.append({"role": "assistant", "content": response})

# ── SIDEBAR - Memory Info 
with st.sidebar:
    st.header("🧠 Conversation Memory")
    st.info(f"Messages stored: {len(st.session_state.chat_history)}")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        # Memory reset 
        st.session_state.pop("conversation")
        st.rerun()

    st.divider()
    st.markdown("*Domain:* Medical & Health")
    st.markdown("*Model:* LLaMA3 (Groq)")
    st.markdown("*Memory:* ConversationBufferMemory")
    st.markdown("*Framework:* LangChain")
    st.divider()
    st.warning("⚕️ For educational purposes only. Always consult a licensed doctor.")