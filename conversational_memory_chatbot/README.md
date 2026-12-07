# Groq Conversational Memory Chatbot

A local Streamlit demo that combines Groq chat, context-window management, RAG, chunking, tool calling, and persistent long-term memory.

## Features

- **Groq LLM:** Generates answers through the Groq API.
- **Context window management:** Estimates token counts, preserves the newest complete chat turns, and trims older turns to an application input budget.
- **RAG:** Extracts PDF/TXT/MD text, creates local embeddings using Chroma's ONNX embedding function, stores vectors in a persistent local Chroma collection, and retrieves top-k passages.
- **Chunking:** Fixed-size, recursive, sentence-based, and semantic grouping.
- **Tool calling:** The model can request `get_employee(employee_id)`, which reads the local demo `employees.json`.
- **Persistent long-term memory:** Manually saved notes are stored in `memory.json` and survive app restarts.
- **No MongoDB or SQLite server required.** ChromaDB runs in embedded persistent mode.

## Requirements

- Windows/macOS/Linux
- Python 3.12 recommended
- A valid Groq API key
- Internet for Groq API calls and the first download of Chroma's default ONNX embedding model

## Windows PowerShell installation

Open the extracted project folder in VS Code. In the terminal, make sure the current directory contains `app.py`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Create your private `.env` file by copying the template:

```powershell
Copy-Item .env.example .env
notepad .env
```

Replace the placeholder with your own valid key:

```text
GROQ_API_KEY=your_real_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Do not share `.env`, commit it, or put it in a ZIP. The `.gitignore` excludes it.

Test authentication:

```powershell
python check_groq.py
```

Expected successful output includes:

```text
ENV file exists: True
API key loaded: True
SUCCESS: Groq authentication is working.
```

Start the app:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## Test plan and expected behavior

### A. Long-term memory

1. In the sidebar, enter: `I am learning Python and building a Groq chatbot.`
2. Click **Save memory**.
3. Ask: `What am I learning?`

Expected: the answer should say Python and may mention the Groq chatbot project, based on the saved note.

4. Stop Streamlit with Ctrl+C and start it again.
5. Ask the same question.

Expected: the answer should still use the saved memory because it is in `memory.json`.

### B. RAG and document upload

1. Upload `documents/sample_knowledge.txt`.
2. Select **Recursive** chunking and click **Process documents**.
3. Ask: `What is RAG and how does it work?`

Expected: an answer describing retrieval plus generation, splitting documents into chunks, embeddings, vector storage, retrieval, and adding passages to the model context. Expand **RAG passages retrieved** to inspect the source passages.

Try these questions too:
- `What is a context window?`
- `What does overlap do in chunking?`
- `Explain tool calling from the sample document.`

Expected: answers should be grounded in the uploaded sample document. If a fact is not in the document, the app's instruction tells the model to say it is not supported by the passages.

### C. Compare chunking strategies

Repeat document processing with each strategy:
- Fixed-size
- Recursive
- Sentence-based
- Semantic

Ask the same RAG question after each processing run. Inspect the retrieved passages. The number and boundaries of chunks can differ; the answer may be similar if the relevant text is retrieved.

Suggested starting settings: chunk size 800 characters, overlap 100 characters, top-k 4. These are demonstration defaults, not universal optimal settings.

### D. Tool calling

Ask:
- `Find employee 101.`
- `What department does employee 102 work in?`
- `Find employee 104.`

Expected sample data:
- 101: Rahul, IT
- 102: Priya, HR
- 104: Sneha, IT

The model should request the employee tool, the Python function reads `employees.json`, and the returned result is used to compose the answer.

Also test: `Find employee 999.`

Expected: no employee found with ID 999. The model should not invent a record.

### E. Context-window management

1. Set the application input budget to 1500 tokens.
2. Have a multi-turn conversation, for example:
   - `Explain RAG in two sentences.`
   - `Now explain chunking.`
   - `What was my first question?`
3. Open **Context-window usage (estimated)** after a response.

Expected: the panel displays the application budget, estimated system/history/question token counts, estimated input total, and how many complete prior turns were retained. Under a small budget, older turns may be omitted.

Increase the budget and repeat. More recent conversation turns may fit. Token values are estimates, not exact provider usage.

## What the application does internally

1. Streamlit receives the user's question.
2. The app searches Chroma for relevant document chunks.
3. The app loads saved notes from `memory.json`.
4. It builds a system prompt containing the relevant memories and retrieved document passages.
5. It estimates token use and trims old complete conversation turns to fit the configured input budget.
6. It sends the prompt and available tool schema to the Groq model.
7. If the model requests `get_employee`, Python executes the function and reads `employees.json`.
8. The tool result is returned to the model, which generates the final answer.
9. The answer and user question are added to the current Streamlit chat history.

## Important limitations

- The context budget is an application-level estimate, not the model's maximum context-window specification.
- `cl100k_base` is used for approximate token counting; provider-side token accounting may differ.
- Streamlit chat history is session state and is not persisted across app restarts. Long-term notes are persisted separately in `memory.json`.
- `memory.json` is a simple local, single-user store. It is not encrypted or designed for multi-user concurrent production use.
- Chroma stores vectors under `chroma_db/`; that folder persists between runs.
- PDF extraction uses text extraction. Scanned/image-only PDFs need OCR and may yield no text.
- Semantic chunking here is a simple adjacent-sentence similarity demonstration, not a production semantic segmentation system.
- Employee records are fictional demo data. Do not use this example for confidential employee information without authentication, authorization, and appropriate data protection.
- Groq API calls require internet and may be subject to account rate limits.

## Project structure

```text
conversational_memory_chatbot/
├── app.py
├── check_groq.py
├── memory_demo.py
├── requirements.txt
├── .env.example
├── .gitignore
├── employees.json
├── memory.json
└── documents/
    └── sample_knowledge.txt
```
