"""
ingest.py — Document loading, chunking, and embedding into Qdrant.

Responsibilities:
- Load TXT and PDF files from a directory
- Split documents into chunks with recursive character splitter
- Generate embeddings using HuggingFace BGE model
- Store in Qdrant (create or reuse collection)
- Avoid re-embedding if data already exists
"""

import os
import logging
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    EMBEDDING_NORMALIZE,
    EMBEDDING_DEVICE,
    QDRANT_URL,
    QDRANT_COLLECTION,
    DOCUMENTS_DIR,
    logger,
)

# ──────────────────────────────────────────────────────────────────────
# Module logger
# ──────────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)


class DocumentIngester:
    """
    Handles document loading, chunking, and embedding into Qdrant.
    
    Features:
    - Supports TXT and PDF files
    - Uses RecursiveCharacterTextSplitter with configurable chunk size/overlap
    - Normalizes embeddings for better retrieval
    - Reuses existing Qdrant collections
    - Tracks source metadata
    """

    def __init__(self):
        """Initialize the ingester with embeddings and vectorstore."""
        log.info("Initializing DocumentIngester...")
        
        # Load embeddings model
        log.info(f"Loading embeddings model: {EMBEDDING_MODEL}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": EMBEDDING_NORMALIZE},
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )
        
        # Vectorstore initialized lazily in embed_and_store
        self.vectorstore = None
        
        log.info("DocumentIngester initialized!")

    def _load_txt_file(self, file_path: str) -> List[dict]:
        """
        Load a TXT file.
        
        Args:
            file_path (str): Path to the TXT file.
        
        Returns:
            List[dict]: List of documents with content and metadata.
        """
        log.info(f"Loading TXT file: {file_path}")
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        
        # Add source metadata
        for doc in docs:
            doc.metadata["source"] = os.path.basename(file_path)
            doc.metadata["file_type"] = "txt"
        
        log.info(f"Loaded {len(docs)} document(s) from {file_path}")
        return docs

    def _load_pdf_file(self, file_path: str) -> List[dict]:
        """
        Load a PDF file.
        
        Args:
            file_path (str): Path to the PDF file.
        
        Returns:
            List[dict]: List of documents (one per page) with content and metadata.
        """
        log.info(f"Loading PDF file: {file_path}")
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        
        # Add source metadata
        for doc in docs:
            doc.metadata["source"] = os.path.basename(file_path)
            doc.metadata["file_type"] = "pdf"
        
        log.info(f"Loaded {len(docs)} page(s) from {file_path}")
        return docs

    def load_documents(self, directory: Optional[str] = None) -> List[dict]:
        """
        Load all TXT and PDF files from a directory.
        
        Args:
            directory (str, optional): Directory path. Defaults to DOCUMENTS_DIR from config.
        
        Returns:
            List[dict]: Combined list of all loaded documents.
        """
        if directory is None:
            directory = DOCUMENTS_DIR
        
        # Create directory if it doesn't exist
        Path(directory).mkdir(parents=True, exist_ok=True)
        
        log.info(f"Loading documents from: {directory}")
        
        all_docs = []
        
        # Find all TXT and PDF files
        for file_path in Path(directory).rglob("*"):
            if file_path.is_file():
                try:
                    if file_path.suffix.lower() == ".txt":
                        docs = self._load_txt_file(str(file_path))
                        all_docs.extend(docs)
                    elif file_path.suffix.lower() == ".pdf":
                        docs = self._load_pdf_file(str(file_path))
                        all_docs.extend(docs)
                except Exception as e:
                    log.error(f"Error loading {file_path}: {e}")
                    continue
        
        log.info(f"Total documents loaded: {len(all_docs)}")
        return all_docs

    def chunk_documents(self, documents: List[dict]) -> List[dict]:
        """
        Split documents into chunks using RecursiveCharacterTextSplitter.
        
        Args:
            documents (List[dict]): Raw documents to split.
        
        Returns:
            List[dict]: Chunked documents.
        """
        log.info(f"Chunking {len(documents)} document(s)...")
        log.info(f"Chunk size: {CHUNK_SIZE}, overlap: {CHUNK_OVERLAP}")
        
        chunked_docs = self.text_splitter.split_documents(documents)
        
        log.info(f"Total chunks created: {len(chunked_docs)}")
        return chunked_docs

    def embed_and_store(self, documents: List[dict]) -> int:
        """
        Generate embeddings and store documents in Qdrant.
        
        Args:
            documents (List[dict]): Documents (typically chunked) to embed and store.
        
        Returns:
            int: Number of documents stored.
        """
        if not documents:
            log.warning("No documents to embed and store.")
            return 0
        
        log.info(f"Embedding and storing {len(documents)} document(s) in Qdrant...")
        
        try:
            # Initialize vectorstore on first use
            if self.vectorstore is None:
                log.info(f"Creating Qdrant collection at {QDRANT_URL}: {QDRANT_COLLECTION}")
                
                # Parse URL to get host and port
                url = QDRANT_URL.replace("http://", "").replace("https://", "")
                if ":" in url:
                    host, port_str = url.rsplit(":", 1)
                    try:
                        port = int(port_str)
                    except ValueError:
                        host = url
                        port = 6333
                else:
                    host = url
                    port = 6333
                
                # Create Qdrant client and create collection if it doesn't exist
                client = QdrantClient(host=host, port=port)
                vector_size = self.embeddings.embed_query("test").__len__()
                
                try:
                    # Try to check if collection exists
                    client.get_collection(QDRANT_COLLECTION)
                    log.info(f"Collection '{QDRANT_COLLECTION}' already exists")
                except Exception:
                    # Collection doesn't exist, create it
                    log.info(f"Creating new collection '{QDRANT_COLLECTION}' with vector size {vector_size}")
                    client.create_collection(
                        collection_name=QDRANT_COLLECTION,
                        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                    )
                
                # Now use langchain-qdrant to manage this collection
                self.vectorstore = Qdrant.from_existing_collection(
                    collection_name=QDRANT_COLLECTION,
                    embedding=self.embeddings,
                    url=QDRANT_URL,
                )
                
                # Add the first batch of documents
                self.vectorstore.add_documents(documents)
                log.info(f"Successfully stored {len(documents)} document(s).")
                return len(documents)
            else:
                # Vectorstore exists, add documents to it
                self.vectorstore.add_documents(documents)
                log.info(f"Successfully stored {len(documents)} document(s).")
                return len(documents)
        except Exception as e:
            log.error(f"Error storing documents: {e}")
            raise

    def ingest(self, directory: Optional[str] = None) -> int:
        """
        Full ingestion pipeline: load -> chunk -> embed -> store.
        
        Args:
            directory (str, optional): Source directory. Defaults to DOCUMENTS_DIR.
        
        Returns:
            int: Number of chunks stored.
        """
        log.info("="*60)
        log.info("Starting document ingestion pipeline...")
        log.info("="*60)
        
        # Load documents
        documents = self.load_documents(directory)
        if not documents:
            log.warning("No documents found. Exiting.")
            return 0
        
        # Chunk documents
        chunked_docs = self.chunk_documents(documents)
        if not chunked_docs:
            log.warning("No chunks created. Exiting.")
            return 0
        
        # Embed and store
        count = self.embed_and_store(chunked_docs)
        
        log.info("="*60)
        log.info(f"Ingestion complete! {count} chunks stored.")
        log.info("="*60)
        
        return count

    def get_collection_info(self) -> dict:
        """
        Get info about the current Qdrant collection.
        
        Returns:
            dict: Collection info (points count, vectors size, etc.).
        """
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient(url=QDRANT_URL)
            collection_info = client.get_collection(QDRANT_COLLECTION)
            return {
                "points_count": collection_info.points_count,
                "vectors_size": collection_info.config.params.vectors.size,
            }
        except Exception as e:
            log.error(f"Error getting collection info: {e}")
            return {}


def main():
    """
    Entry point for document ingestion.
    
    Usage:
        python ingest.py
    """
    import sys
    
    ingester = DocumentIngester()
    
    # Ask user for directory
    print("\n📚 Document Ingestion Pipeline")
    print("="*50)
    
    directory = input(f"Enter document directory (default: {DOCUMENTS_DIR}): ").strip()
    if not directory:
        directory = DOCUMENTS_DIR
    
    # Run ingestion
    try:
        count = ingester.ingest(directory)
        if count > 0:
            info = ingester.get_collection_info()
            print(f"\n✅ Success! {count} chunks stored.")
            if info:
                print(f"   Collection info: {info}")
        else:
            print("\n⚠️  No documents were ingested.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
