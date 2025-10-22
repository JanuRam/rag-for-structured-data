#!/usr/bin/env python3
"""
RAG System Module for Sakila Database
Handles the complete RAG pipeline: Query -> Semantic Search -> Knowledge Retrieval -> LLM Generation -> SQL Execution
"""

import sqlite3
import pandas as pd
import time
from pathlib import Path
from typing import Dict, List, Any, Optional

# Import our custom modules
from database_analyzer import SakilaAnalyzer, save_analysis_to_file
from vector_index import SakilaVectorIndex
from llm_sql_generator import SakilaSQLGenerator


class SakilaRAGSystem:
    """Complete RAG system integrating semantic search, knowledge retrieval, and generation."""
    
    def __init__(self, db_path: str, schema_path: str, api_key: Optional[str] = None):
        """Initialize the RAG system."""
        self.db_path = Path(db_path)
        self.schema_path = Path(schema_path)
        self.api_key = api_key
        
        # Initialize components
        self.analyzer = None
        self.sql_generator = None
        self.vector_system = None
        self.conn = None
        self.cursor = None
        
        # RAG session data
        self.session_queries = []
        self.session_results = []
        self.retrieved_contexts = []
        
    def initialize_system(self) -> bool:
        """Initialize all RAG system components."""
        try:
            print("🔧 Initializing Sakila RAG System...")
            
            # Check if database exists
            if not self.db_path.exists():
                print(f"❌ Database not found: {self.db_path}")
                return False
            
            # Initialize analyzer
            self.analyzer = SakilaAnalyzer(str(self.db_path))
            print("✅ Database analyzer initialized")
            
            # Check if schema file exists, if not generate it
            if not self.schema_path.exists():
                print("📊 Schema file not found, generating from database...")
                self.generate_schema_file()
            else:
                print("✅ Schema file found")
            
            # Initialize SQL generator
            if self.api_key:
                self.sql_generator = SakilaSQLGenerator(str(self.schema_path), self.api_key)
                print("✅ SQL generator initialized with Gemini API")
            else:
                self.sql_generator = SakilaSQLGenerator(str(self.schema_path))
                print("⚠️  SQL generator initialized without API key (prompt generation only)")
            
            # Initialize vector index system
            self.vector_system = SakilaVectorIndex(str(self.db_path), str(self.schema_path))
            if not self.vector_system.initialize_system():
                print("❌ Vector index system initialization failed")
                return False
            print("✅ Vector index system initialized")
            
            # Connect to database for query execution
            self.connect_to_database()
            
            print("🎉 RAG system initialization completed!")
            return True
            
        except Exception as e:
            print(f"❌ Error initializing RAG system: {e}")
            return False
    
    def generate_schema_file(self):
        """Generate schema file from database analysis."""
        try:
            print("🔍 Analyzing database structure...")
            
            # Connect and analyze
            self.analyzer.connect()
            analysis = self.analyzer.analyze_database()
            self.analyzer.disconnect()
            
            # Save analysis
            save_analysis_to_file(analysis, str(self.schema_path))
            
        except Exception as e:
            print(f"❌ Error generating schema: {e}")
            raise
    
    def connect_to_database(self):
        """Connect to database for query execution."""
        try:
            self.conn = sqlite3.connect(str(self.db_path))
            self.cursor = self.conn.cursor()
            print("✅ Database connection established for query execution")
        except sqlite3.Error as e:
            print(f"❌ Error connecting to database: {e}")
            raise
    
    def disconnect_from_database(self):
        """Disconnect from database."""
        if self.conn:
            self.conn.close()
            print("✅ Database connection closed")
    
    def semantic_search_retrieval(self, query: str, top_k: int = 10) -> Dict[str, Any]:
        """Step 1: Semantic search to retrieve relevant context."""
        print(f"🔍 Step 1: Semantic search for '{query}'")
        
        # Perform semantic search
        search_results = self.vector_system.semantic_search(query, top_k)
        
        # Categorize results
        retrieval_context = {
            'query': query,
            'total_results': len(search_results),
            'tables': [],
            'columns': [],
            'relationships': [],
            'sample_data': [],
            'general_context': []
        }
        
        for result in search_results:
            metadata = result['metadata']
            context_item = {
                'content': result['content'],
                'score': result['score'],
                'type': metadata['type'],
                'table': metadata.get('table'),
                'column': metadata.get('column')
            }
            
            if metadata['type'] in ['table_overview', 'column', 'foreign_key']:
                if metadata['table']:
                    retrieval_context['tables'].append(context_item)
            elif metadata['type'] == 'relationship':
                retrieval_context['relationships'].append(context_item)
            elif metadata['type'] in ['sample_data', 'sample_row']:
                retrieval_context['sample_data'].append(context_item)
            else:
                retrieval_context['general_context'].append(context_item)
        
        print(f"✅ Retrieved {len(search_results)} relevant contexts")
        return retrieval_context
    
    def knowledge_retrieval(self, query: str, retrieval_context: Dict[str, Any]) -> Dict[str, Any]:
        """Step 2: Enhanced knowledge retrieval based on semantic search results."""
        print(f"📚 Step 2: Enhanced knowledge retrieval")
        
        knowledge_context = {
            'query': query,
            'relevant_tables': set(),
            'table_schemas': {},
            'relationships': [],
            'sample_data': [],
            'query_intent': self.analyze_query_intent(query)
        }
        print("Retrieval context: ", retrieval_context)
        # Extract relevant tables from semantic search
        for item in retrieval_context['tables']:
            if item['table']:
                knowledge_context['relevant_tables'].add(item['table'])
        
        # Get comprehensive schema for relevant tables
        for table_name in knowledge_context['relevant_tables']:
            table_context = self.vector_system.get_table_context(table_name)
            knowledge_context['table_schemas'][table_name] = table_context
        
        # Add relationship information
        knowledge_context['relationships'] = retrieval_context['relationships']
        
        # Add sample data
        knowledge_context['sample_data'] = retrieval_context['sample_data']
        
        print(f"✅ Retrieved knowledge for {len(knowledge_context['relevant_tables'])} tables")
        return knowledge_context
    
    def analyze_query_intent(self, query: str) -> Dict[str, Any]:
        """Analyze query intent to guide knowledge retrieval."""
        query_lower = query.lower()
        
        intent = {
            'type': 'unknown',
            'entities': [],
            'operations': [],
            'filters': []
        }
        
        # Detect query type
        if any(word in query_lower for word in ['find', 'show', 'list', 'get', 'retrieve']):
            intent['type'] = 'select'
        elif any(word in query_lower for word in ['count', 'total', 'number', 'how many']):
            intent['type'] = 'count'
        elif any(word in query_lower for word in ['average', 'avg', 'mean']):
            intent['type'] = 'aggregate'
        elif any(word in query_lower for word in ['top', 'highest', 'maximum', 'max']):
            intent['type'] = 'ranking'
        elif any(word in query_lower for word in ['group', 'by']):
            intent['type'] = 'grouping'
        
        # Detect entities (table names)
        table_keywords = {
            'film': ['film', 'movie', 'cinema'],
            'customer': ['customer', 'client', 'user'],
            'actor': ['actor', 'performer', 'star'],
            'rental': ['rental', 'rent', 'borrow'],
            'payment': ['payment', 'pay', 'transaction'],
            'store': ['store', 'shop', 'location'],
            'staff': ['staff', 'employee', 'worker'],
            'category': ['category', 'genre', 'type']
        }
        
        for table, keywords in table_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                intent['entities'].append(table)
        
        # Detect operations
        if 'join' in query_lower or any(word in query_lower for word in ['with', 'and', 'together']):
            intent['operations'].append('join')
        if 'order' in query_lower or 'sort' in query_lower:
            intent['operations'].append('order')
        if 'limit' in query_lower or 'top' in query_lower:
            intent['operations'].append('limit')
        
        return intent
    
    def create_rag_context(self, query: str, knowledge_context: Dict[str, Any]) -> str:
        print("Knowledge context: ", knowledge_context)
        """Step 3: Create comprehensive RAG context for LLM."""
        print(f"🤖 Step 3: Creating RAG context")
        
        rag_context = f"""
# RAG CONTEXT FOR SAKILA DATABASE QUERY

## User Query:
{query}

## Query Intent Analysis:
- Type: {knowledge_context['query_intent']['type']}
- Entities: {', '.join(knowledge_context['query_intent']['entities'])}
- Operations: {', '.join(knowledge_context['query_intent']['operations'])}

## Relevant Database Schema:

"""
        
        # Add table schemas
        for table_name, table_context in knowledge_context['table_schemas'].items():
            rag_context += f"### Table: {table_name}\n"
            if table_context['overview']:
                rag_context += f"{table_context['overview']}\n"
            
            rag_context += f"Columns:\n"
            for col in table_context['columns']:
                rag_context += f"- {col['name']}: {col['content']}\n"
            
            if table_context['foreign_keys']:
                rag_context += f"Foreign Keys:\n"
                for fk in table_context['foreign_keys']:
                    rag_context += f"- {fk['column']}: {fk['content']}\n"
            
            rag_context += "\n"
        
        # Add relationships
        if knowledge_context['relationships']:
            rag_context += "## Key Relationships:\n"
            for rel in knowledge_context['relationships']:
                rag_context += f"- {rel['content']} (Relevance: {rel['score']:.3f})\n"
            rag_context += "\n"
        
        # Add sample data insights
        if knowledge_context['sample_data']:
            rag_context += "## Sample Data Insights:\n"
            for sample in knowledge_context['sample_data'][:5]:  # Limit to 5 samples
                rag_context += f"- {sample['content']} (Relevance: {sample['score']:.3f})\n"
            rag_context += "\n"
        
        # Add query guidance
        rag_context += f"""
## Query Guidance:
Based on the semantic search results and query intent analysis, focus on:
- Tables: {', '.join(knowledge_context['relevant_tables'])}
- Query Type: {knowledge_context['query_intent']['type']}
- Key Operations: {', '.join(knowledge_context['query_intent']['operations'])}

Use the provided schema information to generate accurate SQL queries.
"""
        
        return rag_context
    
    def generate_rag_response(self, query: str, rag_context: str) -> Dict[str, Any]:
        """Step 4: Generate response using RAG-enhanced context."""
        print(f"🎯 Step 4: Generating RAG response")
        
        if not self.sql_generator or not self.api_key:
            return {
                "success": False,
                "error": "SQL generator or API key not available for RAG response generation"
            }
        
        try:
            # Create enhanced prompt with RAG context
            enhanced_prompt = f"""
You are an expert SQL query generator for the Sakila database. Use the provided RAG context to generate accurate SQL queries.

{rag_context}

## Instructions:
1. Analyze the user query and the provided RAG context
2. Generate a syntactically correct SQL query
3. Use the relevant tables and relationships identified in the context
4. Consider the query intent and operations needed
5. Provide detailed explanation of your approach

## Response Format:
You MUST respond with a valid JSON object in the following exact format:

```json
{{
  "sql_query": "SELECT ... FROM ... WHERE ...",
  "explanation": "Detailed explanation of the query and approach",
  "tables_used": ["table1", "table2"],
  "key_relationships": [
    {{
      "from_table": "table1",
      "from_column": "column1", 
      "to_table": "table2",
      "to_column": "column2",
      "relationship_type": "foreign_key"
    }}
  ],
  "query_type": "SELECT|INSERT|UPDATE|DELETE",
  "complexity": "simple|medium|complex",
  "estimated_rows": "approximate number of rows",
  "notes": "Additional notes about the query",
  "rag_context_used": true
}}
```

IMPORTANT: 
- Return ONLY the JSON object, no markdown formatting
- Use the RAG context to make informed decisions
- Ensure all string values are properly escaped
- Make sure the JSON is valid and parseable
"""
            
            # Generate SQL using enhanced prompt
            result = self.sql_generator.generate_sql_with_custom_prompt(enhanced_prompt)
            
            if result.get("success", False):
                # Add RAG metadata
                data = result['data']
                data['rag_context_used'] = True
                data['rag_context_summary'] = {
                    'relevant_tables': list(self.retrieved_contexts[-1]['relevant_tables']) if self.retrieved_contexts else [],
                    'query_intent': self.retrieved_contexts[-1]['query_intent']['type'] if self.retrieved_contexts else 'unknown'
                }
            
            return result
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Error generating RAG response: {str(e)}"
            }
    
    def execute_query(self, sql_query: str, limit: int = 100) -> Dict[str, Any]:
        """Execute SQL query and return results."""
        if not self.cursor:
            return {"error": "Database connection not established"}
        
        try:
            print(f"🔄 Executing query: {sql_query[:100]}...")
            
            # Execute query
            start_time = time.time()
            self.cursor.execute(sql_query)
            
            # Get column names
            columns = [description[0] for description in self.cursor.description]
            
            # Fetch results with limit
            rows = self.cursor.fetchmany(limit)
            execution_time = time.time() - start_time
            
            # Convert to list of dictionaries
            results = []
            for row in rows:
                row_dict = {}
                for i, value in enumerate(row):
                    row_dict[columns[i]] = value
                results.append(row_dict)
            
            return {
                "success": True,
                "columns": columns,
                "data": results,
                "row_count": len(results),
                "execution_time": execution_time,
                "query": sql_query
            }
            
        except sqlite3.Error as e:
            return {
                "success": False,
                "error": f"SQL execution error: {str(e)}",
                "query": sql_query
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Unexpected error: {str(e)}",
                "query": sql_query
            }
    
    def process_rag_query(self, query: str) -> Dict[str, Any]:
        """Complete RAG pipeline: Query -> Semantic Search -> Knowledge Retrieval -> RAG."""
        print(f"\n🔍 PROCESSING RAG QUERY: {query}")
        print("=" * 60)
        
        # Step 1: Semantic Search
        retrieval_context = self.semantic_search_retrieval(query)
        
        # Step 2: Knowledge Retrieval
        knowledge_context = self.knowledge_retrieval(query, retrieval_context)
        
        # Store context for later use
        self.retrieved_contexts.append(knowledge_context)
        
        # Step 3: Create RAG Context
        rag_context = self.create_rag_context(query, knowledge_context)
        
        # Step 4: Generate RAG Response
        rag_result = self.generate_rag_response(query, rag_context)
        
        if not rag_result.get("success", False):
            return {
                "success": False,
                "error": f"RAG generation failed: {rag_result.get('error', 'Unknown error')}",
                "natural_language_query": query,
                "retrieval_context": retrieval_context,
                "knowledge_context": knowledge_context
            }
        
        # Step 5: Execute SQL (optional)
        sql_data = rag_result['data']
        sql_query = sql_data['sql_query']
        
        execution_result = self.execute_query(sql_query)
        
        # Combine all results
        combined_result = {
            "success": execution_result.get("success", False),
            "natural_language_query": query,
            "retrieval_context": retrieval_context,
            "knowledge_context": knowledge_context,
            "rag_context": rag_context,
            "rag_generation": rag_result,
            "sql_execution": execution_result,
            "timestamp": time.time()
        }
        
        # Add session tracking
        self.session_queries.append(query)
        self.session_results.append(combined_result)
        
        return combined_result
    
    def format_rag_result(self, result: Dict[str, Any]) -> str:
        """Format RAG result for display."""
        if not result.get("success", False):
            return f"❌ RAG query failed: {result.get('error', 'Unknown error')}"
        
        rag_gen = result.get('rag_generation', {})
        sql_exec = result.get('sql_execution', {})
        retrieval = result.get('retrieval_context', {})
        knowledge = result.get('knowledge_context', {})
        
        formatted = f"""
🎯 RAG QUERY PROCESSED SUCCESSFULLY
==================================

📝 Natural Language Query:
{result['natural_language_query']}

🔍 Semantic Search Results:
   Total Results: {retrieval.get('total_results', 0)}
   Relevant Tables: {len(knowledge.get('relevant_tables', []))}
   Query Intent: {knowledge.get('query_intent', {}).get('type', 'unknown')}

🤖 RAG-Enhanced SQL:
{rag_gen.get('data', {}).get('sql_query', 'N/A')}

📖 RAG Explanation:
{rag_gen.get('data', {}).get('explanation', 'N/A')}

🗂️  Tables Used: {', '.join(rag_gen.get('data', {}).get('tables_used', []))}
⚡ Complexity: {rag_gen.get('data', {}).get('complexity', 'N/A')}
🎯 RAG Context Used: {rag_gen.get('data', {}).get('rag_context_used', False)}

📊 Execution Results:
   Rows Returned: {sql_exec.get('row_count', 0)}
   Execution Time: {sql_exec.get('execution_time', 0):.3f} seconds
   Columns: {', '.join(sql_exec.get('columns', []))}

📄 Data Preview:
"""
        
        # Add data preview
        data = sql_exec.get('data', [])
        if data:
            df = pd.DataFrame(data)
            formatted += df.to_string(index=False, max_rows=10)
        else:
            formatted += "No data returned"
        
        return formatted
    
    def get_rag_statistics(self) -> Dict[str, Any]:
        """Get RAG session statistics."""
        if not self.session_results:
            return {"message": "No RAG queries processed yet"}
        
        successful = sum(1 for r in self.session_results if r.get('success', False))
        failed = len(self.session_results) - successful
        
        # Analyze RAG effectiveness
        rag_used_count = 0
        avg_retrieval_results = 0
        avg_relevant_tables = 0
        
        for result in self.session_results:
            if result.get('success', False):
                rag_gen = result.get('rag_generation', {})
                if rag_gen.get('data', {}).get('rag_context_used', False):
                    rag_used_count += 1
                
                retrieval = result.get('retrieval_context', {})
                avg_retrieval_results += retrieval.get('total_results', 0)
                
                knowledge = result.get('knowledge_context', {})
                avg_relevant_tables += len(knowledge.get('relevant_tables', []))
        
        if successful > 0:
            avg_retrieval_results /= successful
            avg_relevant_tables /= successful
        
        return {
            "total_queries": len(self.session_results),
            "successful_queries": successful,
            "failed_queries": failed,
            "success_rate": successful / len(self.session_results) * 100,
            "rag_context_used": rag_used_count,
            "avg_retrieval_results": avg_retrieval_results,
            "avg_relevant_tables": avg_relevant_tables
        }


if __name__ == "__main__":
    """Test the RAG system module."""
    db_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/data/sakila_master.db"
    schema_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/sakila_analysis.json"
    api_key = None  # Set your API key here for testing
    
    rag_system = SakilaRAGSystem(db_path, schema_path, api_key)
    
    if rag_system.initialize_system():
        # Test RAG query
        test_query = "Find all films starring Penelope Guiness"
        result = rag_system.process_rag_query(test_query)
        
        print(rag_system.format_rag_result(result))
        
        # Test statistics
        stats = rag_system.get_rag_statistics()
        print(f"\n📊 Statistics: {stats}")
        
        rag_system.disconnect_from_database()
        print("🎉 RAG system test completed!")
    else:
        print("❌ RAG system test failed!")
