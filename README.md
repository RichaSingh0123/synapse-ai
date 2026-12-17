# SYNAPSE AI: Agentic Document Intelligence Assistant
Ask questions about your PDFs and get answers with page references.

## Features
- RAG with local MiniLM embeddings and ChromaDB
- LangGraph agent with document search and calculator tools
- PDF parsing, chat interface, retrieved sources

## How it works
PDF → chunks → embeddings → ChromaDB → LangGraph agent ⇄ tools → answer

## Run
    pip install -r requirements.txt
    cp .env.example .env    # add a key from console.groq.com
    streamlit run app.py

## Limitations
Text-based PDFs only (no OCR); the index is not saved between sessions.
