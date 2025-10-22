# Sakila Database RAG System

A Retrieval-Augmented Generation (RAG) system that converts natural language queries into SQL using semantic search and LLM generation for the Sakila database.

## Features

- **Semantic Search**: Vector-based similarity search across database schema
- **RAG Pipeline**: Query → Semantic Search → Knowledge Retrieval → LLM Generation → SQL Execution
- **LLM Integration**: Google Gemini API for SQL query generation
- **Interactive CLI**: Command-line interface with session management
- **Modular Architecture**: Clean separation of concerns for maintainability

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key-here"
```

### 2. Run the System
```bash
python service/main.py
```

### 3. Example Queries
- "Find all films starring Penelope Guiness"
- "Show the top 5 customers by total payment amount"
- "List all films in the Action category"
- "Find customers who have rented more than 10 films"

## Project Structure

```
rag-with-structured-data/
├── data/sakila_master.db          # Sakila database
├── service/
│   ├── main.py                    # Interactive CLI
│   ├── rag_system.py              # RAG pipeline orchestrator
│   ├── database_analyzer.py       # Database analysis
│   ├── vector_index.py            # Vector indexing & semantic search
│   └── llm_sql_generator.py       # LLM integration
├── sakila_analysis.json           # Generated schema analysis
└── requirements.txt               # Dependencies
```

## Architecture

```
main.py
└── rag_system.py
    ├── database_analyzer.py
    ├── vector_index.py
    └── llm_sql_generator.py
```

## Interactive Commands

- **Natural language queries**: Enter your question
- **'help'**: Show example queries
- **'stats'**: Show session statistics
- **'context <query>'**: Show RAG context
- **'search <query>'**: Show semantic search results
- **'clear'**: Clear session data
- **'quit'**: Exit

## Dependencies

- `google-generativeai` - Gemini API integration
- `sentence-transformers` - Text embeddings
- `faiss-cpu` - Vector similarity search
- `json-repair` - Robust JSON parsing
- `pandas` - Data manipulation
- `sqlite3` - Database operations

## Example Output

**Query**: "Find all films starring Penelope Guiness"

**Generated SQL**:
```sql
SELECT f.title, f.description, f.release_year, f.rating
FROM film f
JOIN film_actor fa ON f.film_id = fa.film_id
JOIN actor a ON fa.actor_id = a.actor_id
WHERE a.first_name = 'PENELOPE' AND a.last_name = 'GUINESS';
```

## Testing Individual Modules

```bash
python service/database_analyzer.py    # Test database analysis
python service/vector_index.py         # Test vector indexing
python service/llm_sql_generator.py    # Test LLM generation
python service/rag_system.py           # Test RAG pipeline
```

## Key Components

### SakilaRAGSystem
- Complete RAG pipeline orchestration
- Session management and statistics
- Query execution and result formatting

### SakilaAnalyzer
- Database metadata extraction
- Schema analysis and relationship mapping
- Sample data extraction

### SakilaVectorIndex
- FAISS-based vector indexing
- Semantic search across schema
- Context retrieval for tables

### SakilaSQLGenerator
- Gemini API integration
- JSON response parsing with repair
- Schema context creation

## Error Handling

- **JSON Repair**: Automatic fixing of malformed LLM responses
- **Graceful Degradation**: System continues with partial failures
- **Comprehensive Logging**: Detailed error messages and debugging info
- **Session Recovery**: Maintains state across queries

---

**Note**: Requires a valid Gemini API key for full functionality. The system will work in prompt-generation mode without an API key.