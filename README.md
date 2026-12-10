
# RAG PDF Chatbot

An AI-powered PDF chatbot using Retrieval-Augmented Generation (RAG).

## Features
- Upload PDF documents
- Extract PDF text
- Split text into chunks
- Generate embeddings using Gemini
- Retrieve relevant passages using cosine similarity
- Generate answers using Gemini AI
- Display source pages
- Handle unavailable information

## Technologies
- Python
- Streamlit
- Google Gemini API
- NumPy
- PyPDF

## Installation

```bash
git clone https://github.com/BalaVishnu017/rag-pdf-chatbot.git
cd rag-pdf-chatbot

python -m venv venv
pip install -r requirements.txt
```

Configure GEMINI_API_KEY in your .env file.

## Run

```bash
streamlit run app.py
```

## Architecture

PDF → Text Extraction → Chunking → Embeddings
→ Vector Retrieval → Gemini AI → Answer + Sources

## Deployment
Deployed using Streamlit Community Cloud.
