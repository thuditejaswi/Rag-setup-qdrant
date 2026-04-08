"""
config.py — Central configuration for the Local RAG system.

All tuneable constants live here so every other module imports from a single
source of truth.  Nothing in this file touches the network or filesystem.
"""

import os
import logging

# ──────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("RAG_LOG_LEVEL", "INFO").upper()
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

logging.basicConfig(level=LOG_LEVEL, format=LOG_FORMAT)
logger = logging.getLogger("local-rag")

# ──────────────────────────────────────────────────────────────────────
# Qdrant
# ──────────────────────────────────────────────────────────────────────
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "local_rag")

# ──────────────────────────────────────────────────────────────────────
# Embedding model
# ──────────────────────────────────────────────────────────────────────
# Supported: "BAAI/bge-small-en", "BAAI/bge-base-en", "BAAI/bge-small-en-v1.5", etc.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_NORMALIZE = os.getenv("EMBEDDING_NORMALIZE", "true").lower() == "true"
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# BGE query instruction — prepended to every user query so the model
# produces search-oriented embeddings rather than document-oriented ones.
BGE_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)

# ──────────────────────────────────────────────────────────────────────
# Text splitting
# ──────────────────────────────────────────────────────────────────────
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ──────────────────────────────────────────────────────────────────────
# Retriever
# ──────────────────────────────────────────────────────────────────────
RETRIEVER_TOP_K = 5

# ──────────────────────────────────────────────────────────────────────
# Ollama / LLM
# ──────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# ──────────────────────────────────────────────────────────────────────
# Documents directory (default path for ingestion)
# ──────────────────────────────────────────────────────────────────────
DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", os.path.join(os.path.dirname(__file__), "documents"))

# ──────────────────────────────────────────────────────────────────────
# Chat memory
# ──────────────────────────────────────────────────────────────────────
MEMORY_MAX_TOKENS = 2048  # sliding-window memory limit

# ──────────────────────────────────────────────────────────────────────
# Reranking (placeholder — not yet wired)
# ──────────────────────────────────────────────────────────────────────
RERANKER_ENABLED = False
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
