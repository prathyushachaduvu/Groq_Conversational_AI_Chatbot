# Groq Conversational Memory Chatbot
## Tool Calling + Context Window Management + RAG Chunking (No database server)

This is a local, ZIP-ready learning/demo application. **It does not require MongoDB, SQLite, or any separately installed database server.**

### Included features

1. **Groq LLM** – generates chatbot responses using the Groq API.
2. **Tool calling** – the model can request the Python `get_employee(employee_id)` tool. The application executes that function, reads `employees.json`, and sends the result back to the model.
3. **Conversation context window management** – estimates tokens with `tiktoken` and keeps the newest prior chat messages that fit the configured history budget.
4. **RAG** – extracts text from PDF, TXT, and Markdown uploads, creates embeddings with Chroma's built-in ONNX Runtime embedding function, stores vectors locally using ChromaDB's embedded persistent mode, and retrieves relevant chunks. This avoids importing PyTorch or sentence-transformers.
5. **Chunking strategies** – Fixed-size, Recursive, Sentence-based, and Semantic.
6. **Streamlit UI** – chat interface, document upload, chunking controls, retrieval display, and estimated context usage.

### Requirements

- Windows, macOS, or Linux
- Python 3.10–3.12 recommended
- A Groq API key
- Internet access for Groq API calls and first-time download of the Chroma ONNX embedding model

No MongoDB installation, database service, Docker, or cloud database account is needed.

## Run on Windows (PowerShell)

1. Extract the ZIP file.
2. Open the extracted `conversational_memory_chatbot` folder in VS Code.
3. Open a terminal in that folder.
4. Create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this in the same terminal, then activate again:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

6. Copy `.env.example` to `.env` and put your own Groq API key in `.env`:

   ```text
   GROQ_API_KEY=your_real_groq_api_key
   GROQ_MODEL=openai/gpt-oss-120b
   ```

   Keep `.env` private. Do not include it in the ZIP you send to others.

7. Start the application:

   ```powershell
   python -m streamlit run app.py
   ```

8. Streamlit will show a local URL, usually `http://localhost:8501`. Open it in your browser.

### macOS / Linux quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create `.env` from `.env.example`, add the Groq API key, then run:

```bash
python -m streamlit run app.py
```

## Test the employee tool

The sample `employees.json` contains four demo records. Try:

- `Find employee 101.`
- `What department does employee 102 work in?`
- `Find employee 104.`

The LLM decides whether to call the tool. The Python app runs the tool locally, reads the JSON file, and returns the matching record. The employee tool is read-only.

To add or change demo employees, edit `employees.json`. Each record should have an integer `employee_id`, `name`, `department`, and `salary`.

## Test RAG and chunking

1. Upload a PDF, TXT, or MD file from the sidebar.
2. Choose a chunking strategy.
3. Adjust chunk size, overlap, and number of retrieved chunks.
4. Click **Process documents**.
5. Ask a question answered by the uploaded document.
6. Expand **RAG passages retrieved** to inspect the passages used.

### Chunking strategies

- **Fixed-size:** divides text into fixed character windows, optionally overlapping adjacent chunks.
- **Recursive:** tries paragraph, line, sentence, and word boundaries to keep chunks more coherent.
- **Sentence-based:** groups complete sentences up to the selected character limit.
- **Semantic:** groups adjacent sentences using similarity between sentence embeddings. This is a simple demonstration, not a production-grade semantic chunker.

ChromaDB stores the vector index in the local `chroma_db/` folder. It is an embedded local vector store; no separate server installation is required.

## Context window management

The sidebar lets you set an application input-context budget. The app estimates token counts, reserves space for the system prompt, current question, and response, then trims older conversation messages to fit the history budget.

The displayed count is an estimate. The slider is an application-level budget, not a statement of the model's maximum context length. The app's conversation history is held in Streamlit session state and resets when the session is cleared/restarted.

## Important handoff notes

- The recipient must supply their own Groq API key in a local `.env` file.
- Internet access is needed for the Groq API and the first download of Chroma's ONNX embedding model.
- Employee sample data is local demo data in `employees.json`; do not put confidential company employee data in the ZIP unless your manager has approved it.
- `chroma_db/` is created locally when documents are processed. It is safe to regenerate by uploading and processing the documents again.
- Do not include `.venv/`, `venv/`, `.env`, `__pycache__/`, or real company/private documents in the ZIP.
- This is a single-user demo. JSON file storage is not designed for concurrent multi-user writes or production workloads.

## Project files

- `app.py` – Streamlit UI, Groq integration, tool calling, context trimming, RAG retrieval, and chunking.
- `employees.json` – sample employee records used by the local tool.
- `requirements.txt` – Python dependencies (no `pymongo`).
- `.env.example` – safe API-key configuration template.
- `.gitignore` – excludes local secrets, environments, and generated files.


### Windows DLL troubleshooting note

This version deliberately does not use `sentence-transformers` or PyTorch. RAG embeddings use Chroma's built-in ONNX Runtime embedding function instead, avoiding the `torch\lib\shm.dll` import error reported in some Windows setups. If Windows reports a separate ONNX Runtime DLL error, install the Microsoft Visual C++ 2015–2022 Redistributable (x64) from Microsoft's official download page and reinstall requirements in a fresh virtual environment.
