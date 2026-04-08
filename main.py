"""
main.py — CLI entry point for the Local RAG system.

Provides an interactive Q&A loop where users can ask questions
and receive answers based on ingested documents.

Usage:
    python main.py
"""

import sys
import logging
from typing import Optional

from rag import build_rag_pipeline, RAGPipeline
from config import logger

# ──────────────────────────────────────────────────────────────────────
# Module logger
# ──────────────────────────────────────────────────────────────────────
log = logging.getLogger(__name__)


class RAGChatbot:
    """
    Interactive chatbot interface for the RAG system.
    
    - Manages user input/output
    - Maintains conversation context
    - Handles errors gracefully
    """

    def __init__(self, use_memory: bool = True):
        """
        Initialize the chatbot.
        
        Args:
            use_memory (bool): Whether to enable conversation memory.
        """
        log.info("Initializing RAG Chatbot...")
        try:
            self.pipeline = build_rag_pipeline(use_memory=use_memory)
            self.use_memory = use_memory
            self._conversation_count = 0
            log.info("RAG Chatbot ready!")
        except Exception as e:
            log.error(f"Failed to initialize RAG pipeline: {e}")
            log.error("Make sure Qdrant is running at http://localhost:6333")
            log.error("Make sure Ollama is running at http://localhost:11434")
            raise

    def _print_welcome(self):
        """Print welcome message with instructions."""
        print("\n" + "="*60)
        print("🤖 LOCAL RAG CHATBOT")
        print("="*60)
        print("Ask questions about your documents.")
        print("\nCommands:")
        print("  'quit' or 'exit'   - Exit the chatbot")
        print("  'memory'           - Show conversation history")
        print("  'clear memory'     - Clear conversation history")
        print("  'help'             - Show this help message")
        print("="*60 + "\n")

    def _print_answer(self, result: dict):
        """
        Pretty-print the answer with sources.
        
        Args:
            result (dict): Result dict from pipeline.query()
        """
        print("\n" + "-"*60)
        print("📄 ANSWER:")
        print("-"*60)
        print(result["output"])
        
        if result["sources"]:
            print("\n📎 SOURCES:")
            for i, source in enumerate(result["sources"], 1):
                print(f"  {i}. {source}")
        
        print("-"*60 + "\n")

    def _handle_memory_command(self):
        """Show conversation memory."""
        if not self.use_memory:
            print("\n⚠️  Memory is disabled. Start with use_memory=True.\n")
            return
        
        memory_summary = self.pipeline.get_memory_summary()
        if memory_summary:
            print("\n" + "-"*60)
            print("💭 CONVERSATION MEMORY:")
            print("-"*60)
            print(memory_summary)
            print("-"*60 + "\n")
        else:
            print("\n✨ Conversation memory is empty.\n")

    def _handle_clear_memory_command(self):
        """Clear conversation memory."""
        if not self.use_memory:
            print("\n⚠️  Memory is disabled.\n")
            return
        
        self.pipeline.clear_memory()
        print("\n✨ Conversation memory cleared!\n")

    def _handle_help_command(self):
        """Show help message."""
        self._print_welcome()

    def _handle_user_input(self, user_input: str) -> bool:
        """
        Process user input and execute relevant command or query.
        
        Args:
            user_input (str): The user's input.
        
        Returns:
            bool: False if user wants to exit, True otherwise.
        """
        user_input = user_input.strip().lower()
        
        # Exit commands
        if user_input in ["quit", "exit", "q"]:
            return False
        
        # Memory commands
        if user_input == "memory":
            self._handle_memory_command()
            return True
        
        if user_input == "clear memory":
            self._handle_clear_memory_command()
            return True
        
        # Help command
        if user_input in ["help", "?"]:
            self._handle_help_command()
            return True
        
        # Skip empty input
        if not user_input:
            return True
        
        # Process as a question
        self._conversation_count += 1
        log.info(f"Turn {self._conversation_count}: Processing query...")
        
        try:
            result = self.pipeline.query(user_input)
            self._print_answer(result)
            
            # Optionally add to memory
            if self.use_memory and result["output"]:
                self.pipeline.add_to_memory(user_input, result["output"])
        
        except Exception as e:
            log.error(f"Error processing query: {e}")
            print(f"\n❌ Error: {e}\n")
        
        return True

    def run(self):
        """
        Main loop: continuously accept user input and process queries.
        """
        self._print_welcome()
        
        try:
            while True:
                try:
                    user_input = input("🔍 Ask a question (or 'help'): ").strip()
                    
                    if not self._handle_user_input(user_input):
                        break
                
                except KeyboardInterrupt:
                    print("\n\n👋 Goodbye!\n")
                    break
        
        except Exception as e:
            log.error(f"Unexpected error in main loop: {e}")
            print(f"\n❌ Unexpected error: {e}\n")
            sys.exit(1)


def main():
    """
    Entry point for the RAG chatbot.
    
    Usage:
        python main.py
    """
    log.info("Starting RAG CLI application...")
    
    try:
        # Create and run chatbot (with memory enabled)
        chatbot = RAGChatbot(use_memory=True)
        chatbot.run()
    
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...\n")
        sys.exit(0)
    
    except Exception as e:
        log.error(f"Fatal error: {e}")
        print(f"\n❌ Fatal error: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
