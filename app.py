import os
import streamlit as st
from dotenv import load_dotenv
from agent import build_agent, build_store

load_dotenv()
st.set_page_config(page_title="SYNAPSE AI", page_icon="🧠")
st.title("🧠 SYNAPSE AI")
st.caption("Agentic document intelligence assistant")

if not os.getenv("GROQ_API_KEY"):
    st.error("Add GROQ_API_KEY to a .env file.")
    st.stop()

files = st.sidebar.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
if st.sidebar.button("Process", disabled=not files):
    try:
        with st.spinner("Indexing..."):
            st.session_state.agent = build_agent(build_store(files))
            st.session_state.chat = []
    except Exception as e:
        st.sidebar.error(str(e))

if "agent" not in st.session_state:
    st.info("Upload PDFs and click Process.")
    st.stop()

for role, text in st.session_state.chat:
    st.chat_message(role).write(text)

if question := st.chat_input("Ask about your documents"):
    st.chat_message("user").write(question)
    history = st.session_state.chat[-6:] + [("user", question)]
    try:
        with st.spinner("Thinking..."):
            result = st.session_state.agent.invoke(
                {"messages": history}, {"recursion_limit": 10})
        new = result["messages"][len(history):]
        answer = new[-1].content
        st.chat_message("assistant").write(answer)
        sources = [m.content for m in new if getattr(m, "name", "") == "search_documents"]
        if sources:
            with st.expander("Retrieved sources"):
                st.text("\n\n".join(sources))
        st.session_state.chat += [("user", question), ("assistant", answer)]
    except Exception as e:
        st.error(f"Request failed: {e}")
