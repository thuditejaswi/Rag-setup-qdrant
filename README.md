# 🤖 Local RAG System

A **production-ready, fully local Retrieval-Augmented Generation (RAG) system** that runs 100% offline with no API keys required.

## 📋 Stack

| Component | Technology |
|-----------|-----------|
| **Vector DB** | Qdrant (local) |
| **Embeddings** | HuggingFace BGE (BAAI/bge-small-en-v1.5) |
| **LLM** | Ollama (llama3 or mistral) |
| **Framework** | LangChain |
| **Documents** | TXT, PDF |

---

## 🚀 Quick Start (4 Steps)

### Step 1: Check Prerequisites are Installed

**Windows (open PowerShell):**

```powershell
# Check Python is installed
python --version

# Check Docker is running
docker --version
docker ps

# Check Ollama is installed
ollama --version
```

If any of these fail, [install them first](https://python.org | https://docker.com | https://ollama.ai).

---

### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

This runs once. You'll see many packages being installed (langchain, qdrant, embeddings, etc).

---

### Step 3: Start the Services (Keep These Running)

**Start service 1 - Qdrant (Vector Database):**
```bash
docker-compose up -d
```

Verify it started:
```powershell
curl http://localhost:6333/collections
```
✅ If you see `"status":"ok"`, Qdrant is running.

---

**Start service 2 - Ollama (LLM) - In a NEW terminal:**
```bash
ollama serve
```

Check if llama3 model is already installed:
```bash
ollama list
```

Expected output:
```
NAME            ID              SIZE      MODIFIED
llama3:latest   a6990ed6be41    4.7 GB    20 minutes ago
```

If llama3 is **not listed**, install it (one-time only):
```bash
ollama pull llama3
```

---

### Step 4: Ready to Use

You now have 3 options:

#### Option A: Add Your Documents & Ask Questions

1. **Place your files in `documents/` folder:**
   - ✅ Supports: `.txt` files and `.pdf` files
   - Example: `documents/my-file.pdf` or `documents/notes.txt`

2. **Process documents (first time only):**
   ```bash
   python ingest.py
   ```
   Just press Enter when prompted. It will find and process all files in `documents/`.

3. **Start chatting:**
   ```bash
   python main.py
   ```

   Try these questions:
   - "What is artificial intelligence?"
   - "Explain neural networks"
   - "Summarize the key points"

   Type `quit` to exit.

---

#### Option B: Check System Health

```bash
python -c "from ingest import DocumentIngester; from rag import RAGPipeline; print('[OK] System is ready!')"
```

---

## 📋 Project Structure

```
RAG/
├── main.py              # 🎯 Start here: python main.py
├── ingest.py            # 🎯 Run once: python ingest.py
├── rag.py               # RAG pipeline (imports automatically)
├── config.py            # Settings (all in one place)
├── requirements.txt     # Python packages
├── docker-compose.yml   # Qdrant container setup
├── documents/           # 👈 PUT YOUR FILES HERE (.txt or .pdf)
│   └── sample-ai-guide.txt
├── .gitignore
└── README.md
```

---

## 📄 Adding Documents

### How to Add Your Files:

1. **Supported formats:** `.txt` or `.pdf` files
2. **Where to put them:** `documents/` folder
3. **Run ingestion:**
   ```bash
   python ingest.py
   ```
   You'll see a prompt—just press Enter to use default folder path.
4. **That's it!** Now ask questions in `python main.py`

### Examples:

```
documents/
  ├── research-paper.pdf
  ├── notes.txt
  ├── manual.pdf
  └── faq.txt
```

All files will be automatically:
- ✅ Loaded
- ✅ Split into chunks
- ✅ Converted to embeddings
- ✅ Stored in Qdrant

---

## 🔧 Troubleshooting

### Services Won't Start?

**Qdrant connection error:**
```powershell
# Verify it's running
docker ps
# Output should show: "qdrant" container

# If not running, start it
docker-compose up -d

# Check health
curl http://localhost:6333/collections
```

**Ollama connection error:**
```powershell
# Verify it's running
curl http://localhost:11434/api/tags

# If error, start in new terminal
ollama serve
```

---

### Ollama slow or llama3 missing?

Check what's installed:
```bash
ollama list
```

If `llama3:latest` is not listed, install once:
```bash
ollama pull llama3
```

This **only runs once**—takes ~5 minutes. Afterwards it's cached.

---

### No Documents Being Found?

1. Check folder exists:
   ```powershell
   dir documents\
   ```
2. Make sure files are `.txt` or `.pdf` (not `.docx` or others)
3. Run ingestion again:
   ```bash
   python ingest.py
   ```

---

### Slow Answers from LLM?

This is normal—inference takes 2-10 seconds.

Want it faster? Use a smaller model:
```bash
ollama list              # See what models you have
ollama pull mistral      # Install faster model (one-time)
```

Then edit `config.py`:
```python
OLLAMA_MODEL = "mistral"  # Change from "llama3"
```

---

### GPU Memory Issues?

If you see CUDA errors, force CPU mode in `config.py`:
```python
EMBEDDING_DEVICE = "cpu"  # Change from "cuda"
```

---

## ⚙️ Configuration

Everything is in `config.py`:

```python
QDRANT_URL = "http://localhost:6333"           # Where Qdrant is
QDRANT_COLLECTION = "local_rag"                # Collection name
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"     # Embedding model
OLLAMA_BASE_URL = "http://localhost:11434"     # Where Ollama is
OLLAMA_MODEL = "llama3"                        # Which LLM to use
CHUNK_SIZE = 500                               # How to split documents
CHUNK_OVERLAP = 50                             # Overlap between chunks
RETRIEVER_TOP_K = 5                            # How many docs to retrieve
DOCUMENTS_DIR = "./documents"                  # Where documents are
```

Override settings with environment variables (optional):
```powershell
$env:OLLAMA_MODEL = "mistral"
python main.py
```

---

## 📚 Command Reference

| Task | Command |
|------|---------|
| **Check Python** | `python --version` |
| **Install dependencies** | `pip install -r requirements.txt` |
| **Start Qdrant** | `docker-compose up -d` |
| **Stop Qdrant** | `docker-compose down` |
| **Start Ollama** | `ollama serve` |
| **Check Ollama models** | `ollama list` |
| **Install llama3** | `ollama pull llama3` |
| **Ingest documents** | `python ingest.py` |
| **Run chatbot** | `python main.py` |
| **Test ingestion** | `python -c "from ingest import DocumentIngester; DocumentIngester()"` |

---

## ✅ You're Ready!

```bash
# 1. Qdrant is running (docker-compose up -d)
# 2. Ollama is running (ollama serve in another terminal)
# 3. Documents are in documents/ folder
# 4. Run this:
python main.py
```

Ask questions. Get answers from your documents. No APIs. No cloud. **100% local.**
