#!/usr/bin/env python3
"""
LLM Generator Module for Sakila Database
Handles LLM integration with Gemini API for SQL query generation.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional
import google.generativeai as genai
import json_repair



class SakilaSQLGenerator:
    """Generates SQL queries from natural language using LLM and Sakila schema."""
    
    def __init__(self, schema_file_path: str, api_key: Optional[str] = None):
        """Initialize the SQL generator with schema information."""
        self.schema_file_path = Path(schema_file_path)
        self.schema_data = self._load_schema()
        self.api_key = api_key
        
        if api_key:
            genai.configure(api_key=api_key)
    
    def _load_schema(self) -> Dict[str, Any]:
        """Load the database schema from JSON file."""
        try:
            with open(self.schema_file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"❌ Schema file not found: {self.schema_file_path}")
            raise
        except json.JSONDecodeError as e:
            print(f"❌ Error parsing JSON schema: {e}")
            raise
    
    def _create_schema_context(self) -> str:
        """Create a comprehensive schema context for the LLM."""
        schema_context = f"""
# SAKILA DATABASE SCHEMA

## Database Overview
- Database: {self.schema_data['database_info']['name']}
- Total Tables: {self.schema_data['database_info']['total_tables']}
- Total Relationships: {self.schema_data['database_info']['total_relationships']}

## Table Definitions

"""
        
        for table_name, table_info in self.schema_data['tables'].items():
            schema_context += f"### Table: {table_name}\n"
            schema_context += f"- Row Count: {table_info['row_count']:,}\n"
            schema_context += f"- Primary Keys: {', '.join(table_info['primary_keys']) if table_info['primary_keys'] else 'None'}\n"
            
            # Columns
            schema_context += "- Columns:\n"
            for col in table_info['columns']:
                pk_marker = " (PRIMARY KEY)" if col['primary_key'] else ""
                nn_marker = " NOT NULL" if col['not_null'] else ""
                default_marker = f" DEFAULT {col['default_value']}" if col['default_value'] else ""
                schema_context += f"  - {col['name']}: {col['type']}{pk_marker}{nn_marker}{default_marker}\n"
            
            # Foreign Keys
            if table_info['foreign_keys']:
                schema_context += "- Foreign Keys:\n"
                for fk in table_info['foreign_keys']:
                    schema_context += f"  - {fk['column']} → {fk['references_table']}.{fk['references_column']}\n"
            
            # Sample Data
            if table_info['sample_data']:
                schema_context += "- Sample Data:\n"
                for i, sample in enumerate(table_info['sample_data'][:3]):  # Show first 3 samples
                    schema_context += f"  Row {i+1}: {sample}\n"
            
            schema_context += "\n"
        
        # Add relationships overview
        schema_context += "## Entity Relationships\n"
        for fk in self.schema_data['relationships']['foreign_key_relationships']:
            schema_context += f"- {fk['source_table']}.{fk['source_column']} → {fk['target_table']}.{fk['target_column']}\n"
        
        return schema_context
    
    def generate_sql_query(self, user_query: str, model: str = "gemini-2.0-flash-exp") -> Dict[str, Any]:
        """Generate SQL query using Google Gemini API and return structured JSON response."""
        if not self.api_key:
            return {
                "success": False,
                "error": "Gemini API key not provided. Please set your API key.",
                "prompt": self._create_schema_context()
            }
        
        try:
            prompt = self._create_sql_generation_prompt(user_query)
            
            # Initialize the Gemini model
            model_instance = genai.GenerativeModel(model)
            
            # Generate content
            response = model_instance.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=1500,
                    temperature=0.1,
                )
            )
            
            # Parse JSON response
            json_response = self._parse_json_response(response.text)
            
            return {
                "success": True,
                "data": json_response,
                "raw_response": response.text,
                "prompt": prompt,
                "model_used": model
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Error generating SQL query: {str(e)}",
                "prompt": self._create_schema_context()
            }
    
    def generate_sql_with_custom_prompt(self, custom_prompt: str, model: str = "gemini-2.0-flash-exp") -> Dict[str, Any]:
        """Generate SQL query using a custom prompt (for RAG integration)."""
        if not self.api_key:
            return {
                "success": False,
                "error": "Gemini API key not provided for query generation"
            }
        
        try:
            # Initialize the Gemini model
            model_instance = genai.GenerativeModel(model)
            
            # Generate content using custom prompt
            response = model_instance.generate_content(
                custom_prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=1500,
                    temperature=0.1,
                )
            )
            
            # Parse JSON response
            json_response = self._parse_json_response(response.text)
            
            return {
                "success": True,
                "data": json_response,
                "raw_response": response.text,
                "prompt": custom_prompt,
                "model_used": model
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Error generating SQL with custom prompt: {str(e)}",
                "prompt": custom_prompt
            }
    
    def _create_sql_generation_prompt(self, user_query: str) -> str:
        """Create a comprehensive prompt for SQL query generation."""
        
        schema_context = self._create_schema_context()
        
        prompt = f"""
You are an expert SQL query generator for the Sakila database. Your task is to convert natural language queries into accurate SQL statements.

{schema_context}

## Instructions:
1. Analyze the user's natural language query carefully
2. Identify the relevant tables, columns, and relationships needed
3. Generate a syntactically correct SQL query
4. Use proper JOINs for related tables
5. Include appropriate WHERE clauses, GROUP BY, ORDER BY as needed
6. Use SQLite-compatible syntax
7. Provide explanations for complex queries

## Response Format:
You MUST respond with a valid JSON object in the following exact format:

```json
{{
  "sql_query": "SELECT ... FROM ... WHERE ...",
  "explanation": "Brief explanation of what the query does and why you chose this approach",
  "tables_used": ["table1", "table2", "table3"],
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
  "estimated_rows": "approximate number of rows this query might return",
  "notes": "Any additional notes or warnings about the query"
}}
```

IMPORTANT: 
- Return ONLY the JSON object, no markdown formatting or additional text
- Ensure all string values are properly escaped
- Use double quotes for all JSON keys and string values
- Make sure the JSON is valid and parseable

## User Query:
{user_query}
"""
        
        return prompt
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse and validate JSON response from LLM using json_repair for robust parsing."""
        try:
            # Clean the response text (remove markdown formatting if present)
            cleaned_text = response_text.strip()
            
            # Remove markdown code blocks if present
            if cleaned_text.startswith("```json"):
                cleaned_text = cleaned_text[7:]  # Remove ```json
            if cleaned_text.startswith("```"):
                cleaned_text = cleaned_text[3:]   # Remove ```
            if cleaned_text.endswith("```"):
                cleaned_text = cleaned_text[:-3]  # Remove trailing ```
            
            cleaned_text = cleaned_text.strip()
            
            # Try standard JSON parsing first
            try:
                json_data = json.loads(cleaned_text)
            except json.JSONDecodeError:
                # If standard parsing fails, try json_repair
                print("⚠️  Standard JSON parsing failed, attempting repair...")
                json_data = json_repair.repair_json(cleaned_text)
                print("✅ JSON repair successful")
            
            # Validate required fields
            required_fields = ["sql_query", "explanation", "tables_used", "key_relationships", "query_type", "complexity"]
            for field in required_fields:
                if field not in json_data:
                    json_data[field] = f"Missing {field}"
            
            # Ensure proper data types
            if not isinstance(json_data.get("tables_used"), list):
                json_data["tables_used"] = []
            if not isinstance(json_data.get("key_relationships"), list):
                json_data["key_relationships"] = []
            
            # Add repair indicator if json_repair was used
            if "repair_used" not in json_data:
                json_data["repair_used"] = False
            
            return json_data
            
        except Exception as e:
            # If all parsing attempts fail, return a structured error response
            print(f"❌ All JSON parsing attempts failed: {str(e)}")
            return {
                "sql_query": "SELECT * FROM error_table WHERE parsing_failed = true",
                "explanation": f"Failed to parse JSON response even with repair: {str(e)}",
                "tables_used": ["error_table"],
                "key_relationships": [],
                "query_type": "SELECT",
                "complexity": "simple",
                "estimated_rows": "0",
                "notes": f"JSON parsing error (repair failed): {str(e)}",
                "parse_error": True,
                "repair_used": True,
                "raw_response": response_text
            }


if __name__ == "__main__":
    """Test the LLM generator module."""
    schema_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/sakila_analysis.json"
    api_key = None  # Set your API key here for testing
    
    generator = SakilaSQLGenerator(schema_path, api_key)
    
    # Test query generation
    test_query = "Find all films starring Penelope Guiness"
    result = generator.generate_sql_query(test_query)
    
    print(f"🔍 Test query: {test_query}")
    print("-" * 50)
    
    if result.get("success", False):
        data = result['data']
        print(f"✅ SQL Query: {data['sql_query']}")
        print(f"📖 Explanation: {data['explanation']}")
        print(f"🗂️  Tables Used: {', '.join(data['tables_used'])}")
        print(f"⚡ Complexity: {data['complexity']}")
    else:
        print(f"❌ Error: {result.get('error', 'Unknown error')}")
    
    print("🎉 LLM generator test completed!")
