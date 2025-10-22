#!/usr/bin/env python3
"""
Main Entry Point for Sakila Database RAG System
Interactive command-line interface for the complete RAG pipeline.
"""

import os
import sys
from pathlib import Path

# Import our modular components
from rag_system import SakilaRAGSystem


def main():
    """Main interactive RAG function."""
    print("🎯 SAKILA RAG SYSTEM - RETRIEVAL-AUGMENTED GENERATION")
    print("=" * 70)
    
    # Configuration
    db_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/data/sakila_master.db"
    schema_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/sakila_analysis.json"
    api_key = os.getenv('GEMINI_API_KEY')
    
    # Initialize RAG system
    rag_system = SakilaRAGSystem(db_path, schema_path, api_key)
    
    if not rag_system.initialize_system():
        print("❌ RAG system initialization failed")
        return
    

    
    while True:
        try:
            user_input = input(f"\n🎯 RAG Query {len(rag_system.session_queries) + 1}: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            elif user_input.lower() == 'help':
                print("\n📚 EXAMPLE RAG QUERIES:")
                print("-" * 30)
                examples = [
                    "Find all films starring Penelope Guiness",
                    "Show the top 5 customers by total payment amount",
                    "List all films in the Action category",
                    "Find customers who have rented more than 10 films",
                    "Show the total revenue by store",
                    "Find films with rental rate greater than $4.00",
                    "List actors who appeared in films released in 2006",
                    "Show the average rental duration by film category"
                ]
                for i, example in enumerate(examples, 1):
                    print(f"  {i:2d}. {example}")
                continue
            elif user_input.lower() == 'stats':
                stats = rag_system.get_rag_statistics()
                if "message" in stats:
                    print(f"📊 {stats['message']}")
                else:
                    print(f"\n📊 RAG SESSION STATISTICS:")
                    print(f"   Total Queries: {stats['total_queries']}")
                    print(f"   Successful: {stats['successful_queries']}")
                    print(f"   Failed: {stats['failed_queries']}")
                    print(f"   Success Rate: {stats['success_rate']:.1f}%")
                    print(f"   RAG Context Used: {stats['rag_context_used']}")
                    print(f"   Avg Retrieval Results: {stats['avg_retrieval_results']:.1f}")
                    print(f"   Avg Relevant Tables: {stats['avg_relevant_tables']:.1f}")
                continue
            elif user_input.lower().startswith('context '):
                query = user_input[8:].strip()
                retrieval_context = rag_system.semantic_search_retrieval(query)
                knowledge_context = rag_system.knowledge_retrieval(query, retrieval_context)
                rag_context = rag_system.create_rag_context(query, knowledge_context)
                print(f"\n🎯 RAG CONTEXT FOR: {query}")
                print("-" * 50)
                print(rag_context)
                continue
            elif user_input.lower().startswith('search '):
                query = user_input[7:].strip()
                results = rag_system.vector_system.semantic_search(query, top_k=5)
                print(f"\n🔍 SEMANTIC SEARCH RESULTS FOR: {query}")
                print("-" * 50)
                for i, result in enumerate(results, 1):
                    print(f"{i}. Score: {result['score']:.3f}")
                    print(f"   {result['content']}")
                    print(f"   Type: {result['metadata']['type']}")
                    print()
                continue
            elif user_input.lower() == 'clear':
                rag_system.session_queries = []
                rag_system.session_results = []
                rag_system.retrieved_contexts = []
                print("🧹 RAG session cleared!")
                continue
            
            if not user_input:
                print("⚠️  Please enter a query or type 'help' for examples")
                continue
            
            # Process RAG query
            result = rag_system.process_rag_query(user_input)
            
            # Display result
            print(rag_system.format_rag_result(result))
            
        except KeyboardInterrupt:
            print(f"\n\n👋 Interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            continue
    
    # Final cleanup
    rag_system.disconnect_from_database()
    
    # Final statistics
    if rag_system.session_results:
        stats = rag_system.get_rag_statistics()
        print(f"\n📊 FINAL RAG SESSION SUMMARY:")
        print(f"   Total Queries: {stats['total_queries']}")
        print(f"   Successful: {stats['successful_queries']}")
        print(f"   Success Rate: {stats['success_rate']:.1f}%")
        print(f"   RAG Context Used: {stats['rag_context_used']}")
    
    print(f"\n🎉 RAG session completed!")


if __name__ == "__main__":
    main()