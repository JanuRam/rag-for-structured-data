#!/usr/bin/env python3
"""
Vector Index Module for Sakila Database
Handles vector indexing, semantic search, and FAISS operations.
"""

import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

# External dependencies
try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError as e:
    print(f"❌ Missing required dependency: {e}")
    print("Please install: pip install sentence-transformers faiss-cpu")
    raise


class SakilaVectorIndex:
    """Creates and manages vector index for semantic search of Sakila database."""
    
    def __init__(self, db_path: str, schema_path: str, model_name: str = "all-MiniLM-L6-v2"):
        """Initialize the vector index system."""
        self.db_path = Path(db_path)
        self.schema_path = Path(schema_path)
        self.model_name = model_name
        
        # Initialize components
        self.model = None
        self.index = None
        self.metadata = []
        self.embeddings = None
        
        # Index file paths
        self.index_dir = Path("vector_index")
        self.index_dir.mkdir(exist_ok=True)
        self.index_file = self.index_dir / "faiss_index.bin"
        self.metadata_file = self.index_dir / "metadata.pkl"
        self.embeddings_file = self.index_dir / "embeddings.npy"
        
    def initialize_system(self) -> bool:
        """Initialize the vector indexing system."""
        try:
            print("🔧 Initializing Vector Index System...")
            
            # Load sentence transformer model
            print(f"🤖 Loading sentence transformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("✅ Sentence transformer model loaded")
            
            # Load or create vector index
            if self.index_exists():
                print("📚 Loading existing vector index...")
                self.load_index()
            else:
                print("🔍 Creating new vector index...")
                self.create_index()
            
            print("🎉 Vector index system initialization completed!")
            return True
            
        except Exception as e:
            print(f"❌ Error initializing vector index system: {e}")
            return False
    
    def index_exists(self) -> bool:
        """Check if vector index files exist."""
        return (self.index_file.exists() and 
                self.metadata_file.exists() and 
                self.embeddings_file.exists())
    
    def create_index(self):
        """Create vector index from database schema."""
        try:
            print("🔍 Creating vector index from database schema...")
            
            # Load schema data
            with open(self.schema_path, 'r', encoding='utf-8') as f:
                schema_data = json.load(f)
            
            # Extract text documents for indexing
            documents = self.extract_documents(schema_data)
            print(f"📄 Extracted {len(documents)} documents for indexing")
            
            # Generate embeddings
            print("🔄 Generating embeddings...")
            embeddings = self.model.encode(documents, show_progress_bar=True)
            self.embeddings = embeddings
            
            # Create FAISS index
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)
            
            # Save index and metadata
            self.save_index()
            
            print(f"✅ Vector index created with {len(documents)} documents")
            
        except Exception as e:
            print(f"❌ Error creating vector index: {e}")
            raise
    
    def extract_documents(self, schema_data: Dict[str, Any]) -> List[str]:
        """Extract text documents from schema data for indexing."""
        documents = []
        metadata = []
        
        # Database overview document
        db_info = schema_data.get('database_info', {})
        db_doc = f"Database: {db_info.get('name', 'Unknown')} with {db_info.get('total_tables', 0)} tables and {db_info.get('total_relationships', 0)} relationships"
        documents.append(db_doc)
        metadata.append({
            'type': 'database_overview',
            'table': None,
            'column': None,
            'content': db_doc
        })
        
        # Table documents
        tables = schema_data.get('tables', {})
        for table_name, table_info in tables.items():
            # Table overview document
            table_doc = f"Table {table_name}: {len(table_info.get('columns', []))} columns, {table_info.get('row_count', 0)} rows"
            if table_info.get('primary_keys'):
                table_doc += f", primary keys: {', '.join(table_info['primary_keys'])}"
            if table_info.get('foreign_keys'):
                table_doc += f", {len(table_info['foreign_keys'])} foreign keys"
            
            documents.append(table_doc)
            metadata.append({
                'type': 'table_overview',
                'table': table_name,
                'column': None,
                'content': table_doc
            })
            
            # Column documents
            for col in table_info.get('columns', []):
                col_doc = f"Column {col['name']} in table {table_name}: type {col['type']}"
                if col.get('not_null'):
                    col_doc += ", not null"
                if col.get('primary_key'):
                    col_doc += ", primary key"
                if col.get('default_value'):
                    col_doc += f", default {col['default_value']}"
                
                documents.append(col_doc)
                metadata.append({
                    'type': 'column',
                    'table': table_name,
                    'column': col['name'],
                    'content': col_doc
                })
            
            # Foreign key documents
            for fk in table_info.get('foreign_keys', []):
                fk_doc = f"Foreign key {fk['column']} in table {table_name} references {fk['references_table']}.{fk['references_column']}"
                documents.append(fk_doc)
                metadata.append({
                    'type': 'foreign_key',
                    'table': table_name,
                    'column': fk['column'],
                    'content': fk_doc
                })
            
            # Sample data documents
            sample_data = table_info.get('sample_data', [])
            if sample_data:
                sample_doc = f"Sample data from table {table_name}: {len(sample_data)} example rows"
                documents.append(sample_doc)
                metadata.append({
                    'type': 'sample_data',
                    'table': table_name,
                    'column': None,
                    'content': sample_doc
                })
        
        # Relationship documents
        relationships = schema_data.get('relationships', {}).get('foreign_key_relationships', [])
        for rel in relationships:
            rel_doc = f"Relationship: {rel['source_table']}.{rel['source_column']} → {rel['target_table']}.{rel['target_column']}"
            documents.append(rel_doc)
            metadata.append({
                'type': 'relationship',
                'table': rel['source_table'],
                'column': rel['source_column'],
                'content': rel_doc
            })
        
        self.metadata = metadata
        return documents
    
    def save_index(self):
        """Save vector index and metadata to files."""
        try:
            # Save FAISS index
            faiss.write_index(self.index, str(self.index_file))
            
            # Save metadata
            with open(self.metadata_file, 'wb') as f:
                pickle.dump(self.metadata, f)
            
            # Save embeddings
            np.save(self.embeddings_file, self.embeddings)
            
            print(f"💾 Vector index saved to: {self.index_dir}")
            
        except Exception as e:
            print(f"❌ Error saving vector index: {e}")
            raise
    
    def load_index(self):
        """Load existing vector index and metadata."""
        try:
            # Load FAISS index
            self.index = faiss.read_index(str(self.index_file))
            
            # Load metadata
            with open(self.metadata_file, 'rb') as f:
                self.metadata = pickle.load(f)
            
            # Load embeddings
            self.embeddings = np.load(self.embeddings_file)
            
            print(f"📚 Vector index loaded with {len(self.metadata)} documents")
            
        except Exception as e:
            print(f"❌ Error loading vector index: {e}")
            raise
    
    def semantic_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Perform semantic search on the vector index."""
        if not self.index or not self.model:
            return []
        
        try:
            # Generate query embedding
            query_embedding = self.model.encode([query])
            faiss.normalize_L2(query_embedding)
            
            # Search the index
            scores, indices = self.index.search(query_embedding, top_k)
            
            # Prepare results
            results = []
            for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
                if idx < len(self.metadata):
                    result = {
                        'rank': i + 1,
                        'score': float(score),
                        'metadata': self.metadata[idx],
                        'content': self.metadata[idx]['content']
                    }
                    results.append(result)
            
            return results
            
        except Exception as e:
            print(f"❌ Error in semantic search: {e}")
            return []
    
    def get_table_context(self, table_name: str) -> Dict[str, Any]:
        """Get comprehensive context for a specific table."""
        context = {
            'table_name': table_name,
            'overview': None,
            'columns': [],
            'foreign_keys': [],
            'sample_data': []
        }
        
        for metadata in self.metadata:
            if metadata['table'] == table_name:
                if metadata['type'] == 'table_overview':
                    context['overview'] = metadata['content']
                elif metadata['type'] == 'column':
                    context['columns'].append({
                        'name': metadata['column'],
                        'content': metadata['content']
                    })
                elif metadata['type'] == 'foreign_key':
                    context['foreign_keys'].append({
                        'column': metadata['column'],
                        'content': metadata['content']
                    })
                elif metadata['type'] == 'sample_data':
                    context['sample_data'].append(metadata['content'])
        
        return context


if __name__ == "__main__":
    """Test the vector index module."""
    db_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/data/sakila_master.db"
    schema_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/sakila_analysis.json"
    
    vector_system = SakilaVectorIndex(db_path, schema_path)
    
    if vector_system.initialize_system():
        # Test semantic search
        query = "films starring actors"
        results = vector_system.semantic_search(query, top_k=5)
        
        print(f"\n🔍 Test search for: '{query}'")
        print("-" * 40)
        for result in results:
            print(f"{result['rank']}. Score: {result['score']:.3f}")
            print(f"   {result['content']}")
            print(f"   Type: {result['metadata']['type']}")
            print()
        
        print("🎉 Vector index test completed!")
    else:
        print("❌ Vector index test failed!")
