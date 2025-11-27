"""
SQLite tool for database access and schema introspection.
"""
import sqlite3
from typing import List, Dict, Any, Optional, Tuple
import json


class SQLiteTool:
    """Tool for executing SQL queries and introspecting database schema."""
    
    def __init__(self, db_path: str):
        """
        Initialize SQLite tool.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._ensure_views()
    
    def _ensure_views(self):
        """Create optional lowercase views if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute("CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders")
            cursor.execute('CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details"')
            cursor.execute("CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products")
            cursor.execute("CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers")
            conn.commit()
        finally:
            conn.close()
    
    def get_schema(self) -> str:
        """
        Get database schema using PRAGMA statements.
        
        Returns:
            String representation of schema
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        schema_parts = []
        
        try:
            # Get all table names
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            tables = [row[0] for row in cursor.fetchall()]
            
            for table in tables:
                # Get table info - quote table name if it contains spaces or special chars
                quoted_table = f'"{table}"' if ' ' in table or '-' in table else table
                cursor.execute(f"PRAGMA table_info({quoted_table})")
                columns = cursor.fetchall()
                
                schema_parts.append(f"\nTable: {table}")
                schema_parts.append("Columns:")
                for col in columns:
                    col_id, name, col_type, not_null, default_val, pk = col
                    schema_parts.append(f"  - {name} ({col_type})")
                
                # Get foreign keys
                cursor.execute(f"PRAGMA foreign_key_list({quoted_table})")
                fks = cursor.fetchall()
                if fks:
                    schema_parts.append("Foreign Keys:")
                    for fk in fks:
                        schema_parts.append(f"  - {fk[3]} -> {fk[2]}.{fk[4]}")
        
        finally:
            conn.close()
        
        return "\n".join(schema_parts)
    
    def execute(self, sql: str) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[str]], Optional[str]]:
        """
        Execute SQL query and return results.
        
        Args:
            sql: SQL query string
            
        Returns:
            Tuple of (rows, columns, error)
            - rows: List of dictionaries with results (None if error)
            - columns: List of column names (None if error)
            - error: Error message (None if success)
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Enable column access by name
        cursor = conn.cursor()
        
        try:
            cursor.execute(sql)
            
            # Get column names
            columns = [description[0] for description in cursor.description] if cursor.description else []
            
            # Fetch all rows
            rows = cursor.fetchall()
            
            # Convert to list of dictionaries
            result = [dict(row) for row in rows]
            
            conn.close()
            return result, columns, None
            
        except sqlite3.Error as e:
            error_msg = str(e)
            conn.close()
            return None, None, error_msg
    
    def get_table_names(self) -> List[str]:
        """Get list of all table names."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            return [row[0] for row in cursor.fetchall()]
        finally:
            conn.close()

