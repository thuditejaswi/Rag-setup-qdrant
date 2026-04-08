"""
RAG pipeline: retrieval + question-answering.

Builds the retriever and QA chain using LangChain.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaLLM
from langchain_qdrant import Qdrant
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    EMBEDDING_MODEL,
    EMBEDDING_NORMALIZE,
    EMBEDDING_DEVICE,
    BGE_QUERY_INSTRUCTION,
    RETRIEVER_TOP_K,
    MEMORY_MAX_TOKENS,
    QDRANT_URL,
    QDRANT_COLLECTION,
    logger,
)

# ──────────────────────────────────────────────────────────────────────
# Module logger
# ──────────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)


class RAGPipeline:
    """
    Encapsulates the full RAG pipeline: retriever + LLM + QA chain.
    
    Responsibilities:
    - Initialize embeddings and Qdrant vectorstore
    - Set up the Ollama LLM
    - Create the retriever with top-k
    - Build the QA chain with custom prompts
    - Manage conversation memory (optional)
    """

    def __init__(self, use_memory: bool = True):
        """
        Initialize the RAG pipeline.
        
        Args:
            use_memory (bool): Whether to use conversation memory for multi-turn QA.
        """
        log.info("Initializing RAG pipeline...")
        
        # Initialize embeddings (BGE model)
        log.info(f"Loading embeddings model: {EMBEDDING_MODEL}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": EMBEDDING_NORMALIZE},
        )
        
        # Connect to Qdrant
        log.info(f"Connecting to Qdrant at {QDRANT_URL}")
        self.vectorstore = Qdrant.from_existing_collection(
            collection_name=QDRANT_COLLECTION,
            embedding=self.embeddings,
            url=QDRANT_URL,
        )
        
        # Initialize retriever
        log.info(f"Creating retriever with top_k={RETRIEVER_TOP_K}")
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": RETRIEVER_TOP_K}
        )
        
        # Initialize Ollama LLM
        log.info(f"Initializing Ollama LLM: {OLLAMA_MODEL}")
        self.llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.7,
        )
        
        # Initialize conversation memory (optional)
        self.use_memory = use_memory
        if use_memory:
            log.info("Enabling conversation memory...")
            # Simple list-based memory (stores Q&A pairs)
            self.memory = []
            self.max_memory_messages = int(MEMORY_MAX_TOKENS / 256)  # ~8 messages
        else:
            self.memory = None
        
        # Initialize stored docs (for retrieval results)
        self._stored_docs = []
        
        # Build QA chain
        self._build_qa_chain()
        
        log.info("RAG pipeline initialized successfully!")

    def _build_qa_chain(self):
        """
        Construct a simple QA prompt and chain using Ollama.
        
        The actual retrieval and context formatting is done in the query() method.
        """
        # Custom system prompt
        system_prompt = """You are a helpful assistant that answers questions based ONLY on the provided context.

Instructions:
1. Answer ONLY using information from the context.
2. If the answer is not present in the context, respond with "I don't know" or "This information is not available in the provided context."
3. Be concise and clear.
4. If relevant, cite the source document."""

        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template=system_prompt + "\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:",
        )
        
        # Build a simple chain: format prompt -> call LLM -> parse output
        self.qa_chain = (
            prompt_template
            | self.llm
            | StrOutputParser()
        )
        
        log.info("QA chain built successfully!")

    def _prepare_query(self, query: str) -> str:
        """
        Prepare a user query by prepending the BGE instruction.
        
        BGE models distinguish between query and document embeddings.
        Adding this instruction makes the query embedding more search-oriented.
        
        Args:
            query (str): The original user query.
        
        Returns:
            str: The instruction-prefixed query.
        """
        return BGE_QUERY_INSTRUCTION + query

    def query(self, question: str) -> Dict[str, Any]:
        """
        Submit a question to the RAG pipeline and get an answer.
        
        Args:
            question (str): The user's question.
        
        Returns:
            Dict with keys:
                - "output": The answer text
                - "source_documents": List of retrieved documents
                - "sources": List of source file names (extracted from metadata)
        """
        log.info(f"Processing query: {question}")
        
        # Prepare the query with BGE instruction
        prepared_query = self._prepare_query(question)
        
        # Retrieve documents
        source_documents = []
        try:
            source_documents = self.retriever.invoke(prepared_query)
            self._stored_docs = source_documents
        except Exception as e:
            log.error(f"Error during retrieval: {e}")
            source_documents = []
        
        # Format context from retrieved documents
        context = "\n\n".join([doc.page_content for doc in source_documents])
        
        # Get the answer from the chain
        try:
            answer = self.qa_chain.invoke({
                "context": context,
                "question": question  # Use original question, not prepared_query
            })
        except Exception as e:
            log.error(f"Error during query: {e}")
            answer = f"Error processing query: {str(e)}"
        
        # Extract source document file names
        sources = []
        for doc in source_documents:
            if hasattr(doc, "metadata") and "source" in doc.metadata:
                sources.append(doc.metadata["source"])
        
        log.info(f"Query completed. Sources: {sources}")
        
        return {
            "output": answer if isinstance(answer, str) else str(answer),
            "source_documents": source_documents,
            "sources": sources,
        }

    def stream_query(self, question: str):
        """
        Stream the answer for long responses (future enhancement).
        For now, returns the full answer.
        
        Args:
            question (str): The user's question.
        
        Yields:
            str: Chunks of the answer.
        """
        prepared_query = self._prepare_query(question)
        answer = self.qa_chain.invoke({"question": prepared_query})
        yield answer if isinstance(answer, str) else str(answer)

    def add_to_memory(self, question: str, answer: str):
        """
        Manually add a Q&A pair to conversation memory.
        
        Args:
            question (str): The question.
            answer (str): The answer.
        """
        if isinstance(self.memory, list):
            # Keep only the most recent messages
            self.memory.append({"question": question, "answer": answer})
            if len(self.memory) > self.max_memory_messages:
                self.memory.pop(0)  # Remove oldest message
            log.info("Message added to memory.")

    def clear_memory(self):
        """Clear the conversation memory."""
        if isinstance(self.memory, list):
            self.memory.clear()
            log.info("Memory cleared.")

    def get_memory_summary(self) -> str:
        """Get a summary of the conversation memory."""
        if isinstance(self.memory, list):
            if not self.memory:
                return "No conversation history."
            summary = "Conversation History:\n"
            for i, item in enumerate(self.memory, 1):
                summary += f"\n{i}. Q: {item['question']}\n   A: {item['answer'][:200]}...\n"
            return summary
        return "No memory."


def build_rag_pipeline(use_memory: bool = True) -> RAGPipeline:
    """
    Factory function to instantiate the RAG pipeline.
    
    Args:
        use_memory (bool): Whether to enable conversation memory.
    
    Returns:
        RAGPipeline: An initialized RAG pipeline.
    """
    return RAGPipeline(use_memory=use_memory)
