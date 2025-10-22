#!/usr/bin/env python3
"""
Database Analyzer Module for Sakila Database
Handles database connection, metadata extraction, and schema analysis.
"""

import sqlite3
import json
from pathlib import Path
from typing import Dict, List, Any


class SakilaAnalyzer:
    """Analyzes Sakila database to extract metadata, sample data, and relationships."""
    
    def __init__(self, db_path: str):
        """Initialize the analyzer with database path."""
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database file not found: {db_path}")
        
        self.conn = None
        self.cursor = None
        self.tables_info = {}
        self.relationships = {}
        
    def connect(self):
        """Establish database connection."""
        try:
            self.conn = sqlite3.connect(str(self.db_path))
            self.cursor = self.conn.cursor()
            print(f"✅ Connected to database: {self.db_path}")
        except sqlite3.Error as e:
            print(f"❌ Error connecting to database: {e}")
            raise
    
    def disconnect(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            print("✅ Database connection closed")
    
    def get_table_list(self) -> List[str]:
        """Get list of all tables in the database."""
        query = """
        SELECT name 
        FROM sqlite_master 
        WHERE type='table' AND name NOT LIKE 'sqlite_%'
        ORDER BY name
        """
        self.cursor.execute(query)
        tables = [row[0] for row in self.cursor.fetchall()]
        print(f"📋 Found {len(tables)} tables: {', '.join(tables)}")
        return tables
    
    def extract_table_metadata(self, table_name: str) -> Dict[str, Any]:
        """Extract comprehensive metadata for a table."""
        metadata = {
            'table_name': table_name,
            'columns': [],
            'primary_keys': [],
            'foreign_keys': [],
            'indexes': [],
            'row_count': 0,
            'sample_data': []
        }
        
        # Get column information
        self.cursor.execute(f"PRAGMA table_info({table_name})")
        columns_info = self.cursor.fetchall()
        
        for col in columns_info:
            col_info = {
                'name': col[1],
                'type': col[2],
                'not_null': bool(col[3]),
                'default_value': col[4],
                'primary_key': bool(col[5])
            }
            metadata['columns'].append(col_info)
            
            if col_info['primary_key']:
                metadata['primary_keys'].append(col_info['name'])
        
        # Get foreign key information
        self.cursor.execute(f"PRAGMA foreign_key_list({table_name})")
        foreign_keys = self.cursor.fetchall()
        
        for fk in foreign_keys:
            fk_info = {
                'column': fk[3],
                'references_table': fk[2],
                'references_column': fk[4]
            }
            metadata['foreign_keys'].append(fk_info)
        
        # Get index information
        self.cursor.execute(f"PRAGMA index_list({table_name})")
        indexes = self.cursor.fetchall()
        
        for idx in indexes:
            idx_name = idx[1]
            self.cursor.execute(f"PRAGMA index_info({idx_name})")
            idx_columns = self.cursor.fetchall()
            
            idx_info = {
                'name': idx_name,
                'unique': bool(idx[2]),
                'columns': [col[2] for col in idx_columns]
            }
            metadata['indexes'].append(idx_info)
        
        # Get row count
        self.cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
        metadata['row_count'] = self.cursor.fetchone()[0]
        
        return metadata
    
    def extract_sample_data(self, table_name: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Extract sample data from a table."""
        try:
            query = f"SELECT * FROM {table_name} ORDER BY RANDOM() LIMIT {limit}"
            self.cursor.execute(query)
            
            # Get column names
            columns = [description[0] for description in self.cursor.description]
            
            # Fetch data and convert to list of dictionaries
            rows = self.cursor.fetchall()
            sample_data = []
            
            for row in rows:
                row_dict = {}
                for i, value in enumerate(row):
                    row_dict[columns[i]] = value
                sample_data.append(row_dict)
            
            return sample_data
            
        except sqlite3.Error as e:
            print(f"⚠️  Error extracting sample data from {table_name}: {e}")
            return []
    
    def extract_entity_relationships(self) -> Dict[str, Any]:
        """Extract all entity relationships in the database."""
        relationships = {
            'foreign_key_relationships': [],
            'table_dependencies': {},
            'relationship_graph': {}
        }
        
        tables = self.get_table_list()
        
        for table in tables:
            self.cursor.execute(f"PRAGMA foreign_key_list({table})")
            fks = self.cursor.fetchall()
            
            table_deps = []
            for fk in fks:
                fk_info = {
                    'source_table': table,
                    'source_column': fk[3],
                    'target_table': fk[2],
                    'target_column': fk[4],
                    'on_update': fk[5],
                    'on_delete': fk[6]
                }
                relationships['foreign_key_relationships'].append(fk_info)
                table_deps.append(fk[2])
            
            relationships['table_dependencies'][table] = table_deps
        
        # Build relationship graph
        for table in tables:
            relationships['relationship_graph'][table] = {
                'references': relationships['table_dependencies'].get(table, []),
                'referenced_by': []
            }
        
        # Find tables that reference each table
        for fk_rel in relationships['foreign_key_relationships']:
            target_table = fk_rel['target_table']
            source_table = fk_rel['source_table']
            if target_table in relationships['relationship_graph']:
                relationships['relationship_graph'][target_table]['referenced_by'].append(source_table)
        
        return relationships
    
    def analyze_database(self) -> Dict[str, Any]:
        """Perform complete database analysis."""
        print("🔍 Starting comprehensive database analysis...")
        
        # Get all tables
        tables = self.get_table_list()
        
        # Extract metadata for each table
        print("\n📊 Extracting table metadata...")
        for table in tables:
            print(f"  📋 Analyzing table: {table}")
            metadata = self.extract_table_metadata(table)
            metadata['sample_data'] = self.extract_sample_data(table)
            self.tables_info[table] = metadata
        
        # Extract entity relationships
        print("\n🔗 Extracting entity relationships...")
        self.relationships = self.extract_entity_relationships()
        
        # Compile final analysis
        analysis = {
            'database_info': {
                'name': self.db_path.name,
                'path': str(self.db_path),
                'total_tables': len(tables),
                'total_relationships': len(self.relationships['foreign_key_relationships'])
            },
            'tables': self.tables_info,
            'relationships': self.relationships
        }
        
        print("✅ Database analysis completed!")
        return analysis


def save_analysis_to_file(analysis: Dict[str, Any], output_path: str):
    """Save database analysis to JSON file."""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False, default=str)
        print(f"💾 Analysis saved to: {output_path}")
    except Exception as e:
        print(f"❌ Error saving analysis: {e}")
        raise


if __name__ == "__main__":
    """Test the database analyzer module."""
    db_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/data/sakila_master.db"
    output_path = "/Users/jananiramanathan/Learnings/rag-with-structured-data/sakila_analysis.json"
    
    analyzer = SakilaAnalyzer(db_path)
    analyzer.connect()
    analysis = analyzer.analyze_database()
    analyzer.disconnect()
    
    save_analysis_to_file(analysis, output_path)
    print("🎉 Database analysis test completed!")
