import os
import json
import math
from io import BytesIO
from pathlib import Path

import chromadb
import streamlit as st
import tiktoken
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pypdf import PdfReader

load_dotenv()

# -------------------- CONFIGURATION --------------------
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# Chroma's built-in ONNX embedding model avoids the PyTorch dependency.
PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_PATH = str(PROJECT_DIR / os.getenv("CHROMA_PATH", "chroma_db"))
EMPLOYEE_FILE = PROJECT_DIR / "employees.json"
COLLECTION_NAME = "knowledge_documents"

# -------------------- CACHED RESOURCES --------------------
@st.cache_resource
def get_llm():
    return ChatGroq(model=MODEL_NAME, temperature=0)

@st.cache_resource
def get_embedding_function():
    # Uses Chroma's built-in ONNX Runtime embedding model (not PyTorch).
    return chromadb.utils.embedding_functions.DefaultEmbeddingFunction()

@st.cache_resource
def get_chroma_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function()
    )

def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))
    if not norm_a or not norm_b:
        return 0.0
    return dot_product / (norm_a * norm_b)

# -------------------- LOCAL FILE TOOL (NO DATABASE SERVER) --------------------
@tool
def get_employee(employee_id: int) -> str:
    """Find an employee by employee ID in the local employees.json file."""
    try:
        if not EMPLOYEE_FILE.exists():
            return "Employee data file employees.json was not found."

        with EMPLOYEE_FILE.open("r", encoding="utf-8") as file:
            employees = json.load(file)

        for employee in employees:
            if int(employee.get("employee_id", -1)) == int(employee_id):
                return json.dumps(employee, ensure_ascii=False)

        return f"No employee found with ID {employee_id}."
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        return f"Could not read employee data: {error}"

# -------------------- CHUNKING STRATEGIES --------------------
def fixed_size_chunks(text: str, chunk_size: int, overlap: int):
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks

def sentence_chunks(text: str, chunk_size: int):
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    chunks, current = [], ""
    for sentence in sentences:
        sentence = sentence + "."
        if current and len(current) + len(sentence) > chunk_size:
            chunks.append(current.strip())
            current = ""
        current += sentence + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks

def recursive_chunks(text: str, chunk_size: int, overlap: int):
    # Prefer paragraph, then line, then sentence, then word boundaries.
    separators = ["\n\n", "\n", ". ", " "]
    pieces = [text]
    for separator in separators:
        new_pieces = []
        for piece in pieces:
            if len(piece) <= chunk_size:
                new_pieces.append(piece)
            else:
                new_pieces.extend(piece.split(separator))
        pieces = new_pieces

    chunks, current = [], ""
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if current and len(current) + len(piece) + 1 > chunk_size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            current = (tail + " " + piece).strip()
        else:
            current = (current + " " + piece).strip()
    if current:
        chunks.append(current.strip())
    return chunks

def semantic_chunks(text: str, chunk_size: int):
    # Simple semantic grouping: split into sentences and group adjacent
    # sentences whose embedding similarity is reasonably high.
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    sentences = [s + "." for s in sentences]
    if len(sentences) < 2:
        return [text.strip()] if text.strip() else []

    vectors = get_embedding_function()(sentences)
    chunks, current = [], sentences[0]

    for index in range(1, len(sentences)):
        similarity = cosine_similarity(vectors[index - 1], vectors[index])
        candidate = current + " " + sentences[index]
        if similarity < 0.45 or len(candidate) > chunk_size:
            chunks.append(current.strip())
            current = sentences[index]
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks

def split_into_chunks(text: str, strategy: str, chunk_size: int, overlap: int):
    if strategy == "Fixed-size":
        return fixed_size_chunks(text, chunk_size, overlap)
    if strategy == "Sentence-based":
        return sentence_chunks(text, chunk_size)
    if strategy == "Semantic":
        return semantic_chunks(text, chunk_size)
    return recursive_chunks(text, chunk_size, overlap)

# -------------------- DOCUMENT READING / RAG --------------------
def extract_text(uploaded_file):
    filename = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if filename.endswith(".pdf"):
        reader = PdfReader(BytesIO(raw))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return raw.decode("utf-8", errors="ignore")

def add_document_to_rag(uploaded_file, strategy, chunk_size, overlap):
    text = extract_text(uploaded_file)
    if not text.strip():
        return 0

    chunks = split_into_chunks(text, strategy, chunk_size, overlap)
    if not chunks:
        return 0

    collection = get_chroma_collection()

    ids = [f"{uploaded_file.name}-{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": uploaded_file.name, "chunk_number": i}
        for i in range(len(chunks))
    ]
    # Chroma creates embeddings locally with its built-in ONNX embedding function.
    collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )
    return len(chunks)

def retrieve_relevant_chunks(question: str, top_k: int = 4):
    collection = get_chroma_collection()
    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count())
    )
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    return list(zip(documents, metadatas))

# -------------------- CONTEXT WINDOW MANAGEMENT --------------------
def count_tokens(text: str) -> int:
    try:
        encoder = tiktoken.get_encoding("cl100k_base")
        return len(encoder.encode(text))
    except Exception:
        # Approximate fallback: about four characters per token.
        return max(1, len(text) // 4)

def trim_history(history, token_budget: int):
    """Keep the newest messages that fit the conversation-history token budget."""
    selected = []
    used_tokens = 0
    for message in reversed(history):
        content = str(message.content)
        message_tokens = count_tokens(content)
        if used_tokens + message_tokens > token_budget:
            break
        selected.append(message)
        used_tokens += message_tokens
    selected.reverse()
    return selected, used_tokens

# -------------------- CHAT + TOOL CALLING --------------------
def answer_question(question, history, context_budget, retrieved_chunks):
    llm = get_llm()

    retrieved_text = "\n\n".join(
        f"Source: {metadata.get('source', 'Unknown')}\n{document}"
        for document, metadata in retrieved_chunks
    )
    if not retrieved_text:
        retrieved_text = "No document passages were retrieved."

    system_text = f"""
You are a helpful assistant.
Use the document context below when it is relevant to the user's question.
If the answer is not present in the documents, say so instead of inventing facts.
You may use the get_employee tool when the user asks for employee information.
Do not claim that you looked up employee data unless the get_employee tool was actually called.

DOCUMENT CONTEXT:
{retrieved_text}
"""
    system_tokens = count_tokens(system_text)
    question_tokens = count_tokens(question)
    # Reserve room for the system prompt, current question, and generated answer.
    history_budget = max(500, context_budget - system_tokens - question_tokens - 1200)
    recent_history, history_tokens = trim_history(history, history_budget)

    messages = [SystemMessage(content=system_text)] + recent_history + [
        HumanMessage(content=question)
    ]

    model_with_tools = llm.bind_tools([get_employee])
    response = model_with_tools.invoke(messages)

    # Execute model-requested tools in the Python application.
    # Limit this example to one tool round to keep the workflow easy to understand.
    if response.tool_calls:
        messages.append(response)
        for tool_call in response.tool_calls:
            if tool_call["name"] == get_employee.name:
                tool_result = get_employee.invoke(tool_call["args"])
            else:
                tool_result = "Requested tool is not available."
            messages.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )
        response = llm.invoke(messages)

    usage = {
        "context_budget": context_budget,
        "system_tokens_estimate": system_tokens,
        "history_tokens_estimate": history_tokens,
        "question_tokens_estimate": question_tokens,
        "history_messages_kept": len(recent_history),
    }
    return response.content, usage

# -------------------- STREAMLIT USER INTERFACE --------------------
st.set_page_config(page_title="Groq RAG + Tool Calling Chatbot", page_icon="🤖")
st.title("🤖 Groq AI Chatbot")
st.caption("Groq tool calling + context-window management + local-file employee lookup + RAG chunking")

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to your .env file.")
    st.stop()

with st.sidebar:
    st.header("RAG settings")
    strategy = st.selectbox(
        "Chunking strategy",
        ["Recursive", "Fixed-size", "Sentence-based", "Semantic"]
    )
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 800, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 400, 100, 25)
    top_k = st.slider("Number of retrieved chunks", 1, 8, 4)

    st.divider()
    st.header("Context window settings")
    context_budget = st.slider(
        "Input context budget (estimated tokens)",
        min_value=2000,
        max_value=20000,
        value=10000,
        step=1000
    )
    st.caption(
        "The app estimates token usage and trims older chat messages. "
        "The selected budget is an application limit, not the model's full context limit."
    )

    st.divider()
    st.header("Upload knowledge documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True
    )
    if st.button("Process documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one document first.")
        else:
            total_chunks = 0
            with st.spinner("Reading, chunking, embedding, and storing documents..."):
                for uploaded_file in uploaded_files:
                    total_chunks += add_document_to_rag(
                        uploaded_file, strategy, chunk_size, overlap
                    )
            st.success(f"Processed {len(uploaded_files)} file(s) into {total_chunks} chunks.")

    if st.button("Clear chat history", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.write(message.content)

question = st.chat_input("Ask about your documents or an employee ID...")
if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            retrieved = retrieve_relevant_chunks(question, top_k=top_k)
            try:
                answer, usage = answer_question(
                    question,
                    st.session_state.chat_history,
                    context_budget,
                    retrieved
                )
                st.write(answer)
                with st.expander("Context window usage (estimated)"):
                    st.json(usage)
                if retrieved:
                    with st.expander("RAG passages retrieved"):
                        for document, metadata in retrieved:
                            st.markdown(f"**Source:** {metadata.get('source', 'Unknown')}")
                            st.write(document)
                st.session_state.chat_history.append(HumanMessage(content=question))
                st.session_state.chat_history.append(AIMessage(content=answer))
            except Exception as error:
                st.error(f"Something went wrong: {error}")
