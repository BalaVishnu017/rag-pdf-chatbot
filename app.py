
import os
import numpy as np
import streamlit as st

from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

# -----------------------------
# CONFIGURATION
# -----------------------------

load_dotenv()

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

GENERATIVE_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

# -----------------------------
# API CLIENT
# -----------------------------

def get_api_key():
    key = os.getenv("GEMINI_API_KEY")

    if not key:
        try:
            key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            pass

    if not key:
        raise ValueError(
            "Gemini API key missing. Configure your .env "
            "or Streamlit secrets."
        )

    return key


@st.cache_resource
def get_client():
    return genai.Client(api_key=get_api_key())


# -----------------------------
# PDF TEXT EXTRACTION
# -----------------------------

def extract_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# -----------------------------
# TEXT CHUNKING
# -----------------------------

def create_chunks(pages):
    chunks = []

    for page in pages:
        text = page["text"]

        start = 0

        while start < len(text):
            end = start + CHUNK_SIZE

            chunk = text[start:end].strip()

            if chunk:
                chunks.append({
                    "text": chunk,
                    "page": page["page"]
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# -----------------------------
# GENERATE EMBEDDINGS
# -----------------------------

def generate_embeddings(texts, task_type):
    client = get_client()

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type
        )
    )

    return np.array(
        [item.values for item in response.embeddings],
        dtype=np.float32
    )


# -----------------------------
# VECTOR RETRIEVAL
# -----------------------------

def retrieve_chunks(question, chunks, embeddings):
    query_embedding = generate_embeddings(
        [question],
        "RETRIEVAL_QUERY"
    )[0]

    query_norm = np.linalg.norm(query_embedding)
    document_norms = np.linalg.norm(
        embeddings, axis=1
    )

    scores = (
        embeddings @ query_embedding
    ) / (document_norms * query_norm + 1e-10)

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    results = []

    for index in top_indices:
        results.append({
            **chunks[index],
            "score": float(scores[index])
        })

    return results


# -----------------------------
# GENERATE ANSWER
# -----------------------------

def generate_answer(question, retrieved_chunks):
    client = get_client()

    context = "\n\n".join([
        f"Source: Page {item['page']}\n"
        f"{item['text']}"
        for item in retrieved_chunks
    ])

    prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the question using ONLY the provided context.

Rules:
1. Do not invent information.
2. If the answer is not present in the context,
   clearly say:
   "The information is not available in the uploaded PDF."
3. Give a clear and simple answer.
4. Mention relevant page numbers.
5. Do not use outside knowledge.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=GENERATIVE_MODEL,
        contents=prompt
    )

    return response.text or "No answer was generated."


# -----------------------------
# USER INTERFACE
# -----------------------------

st.title("📚 RAG PDF Chatbot")

st.caption(
    "Upload your PDF and ask questions using Gemini AI."
)

st.sidebar.title("Document Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)

if uploaded_file:
    if st.sidebar.button(
        "Process PDF",
        type="primary"
    ):
        try:
            with st.spinner("Extracting PDF text..."):
                pages = extract_pdf(uploaded_file)

                if not pages:
                    st.error(
                        "No readable text found. "
                        "This may be a scanned PDF."
                    )
                    st.stop()

                chunks = create_chunks(pages)

            with st.spinner("Generating embeddings..."):
                texts = [
                    chunk["text"] for chunk in chunks
                ]

                embeddings = generate_embeddings(
                    texts,
                    "RETRIEVAL_DOCUMENT"
                )

            st.session_state.chunks = chunks
            st.session_state.embeddings = embeddings
            st.session_state.file_name = uploaded_file.name
            st.session_state.messages = []

            st.sidebar.success("PDF processed successfully!")

        except Exception as error:
            st.error(f"PDF processing failed: {error}")


# -----------------------------
# CHAT INTERFACE
# -----------------------------

if "chunks" not in st.session_state:
    st.info(
        "👈 Upload a PDF and click Process PDF to start chatting."
    )

else:
    st.success(
        f"Document ready: {st.session_state.file_name}"
    )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("View PDF sources"):
                    for source in message["sources"]:
                        st.markdown(
                            f"**Page {source['page']}**"
                        )
                        st.write(source["text"])

    question = st.chat_input(
        "Ask a question about your PDF..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:
            with st.chat_message("assistant"):
                with st.spinner("Searching PDF and generating answer..."):

                    results = retrieve_chunks(
                        question,
                        st.session_state.chunks,
                        st.session_state.embeddings
                    )

                    answer = generate_answer(
                        question,
                        results
                    )

                    st.markdown(answer)

                    with st.expander("View PDF sources"):
                        for source in results:
                            st.markdown(
                                f"**Page {source['page']}**"
                            )
                            st.write(source["text"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": results
            })

        except Exception as error:
            st.error(f"Something went wrong: {error}")
