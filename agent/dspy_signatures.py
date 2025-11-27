"""
DSPy Signatures and Modules for Router, NL→SQL, and Synthesizer.
"""
import dspy
from typing import Literal, Optional, Dict, Any, List
import json


# Configure DSPy to use Ollama (local model)
def configure_dspy():
    """Configure DSPy with Ollama local model."""
    try:
        # Try to use Ollama
        lm = dspy.LM(model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M", api_base="http://localhost:11434")
        dspy.configure(lm=lm)
        return True
    except Exception as e:
        print(f"Warning: Could not configure Ollama. Error: {e}")
        print("Please ensure Ollama is running and phi3.5 model is pulled.")
        # Fallback: will need to be configured manually
        return False


# Router Signature: Classify question type
class Router(dspy.Signature):
    """Classify the question to determine if it needs RAG, SQL, or both (hybrid)."""
    
    question: str = dspy.InputField(desc="The user's question")
    route: Literal["rag", "sql", "hybrid"] = dspy.OutputField(desc="The route type: 'rag' for document-only questions, 'sql' for database-only questions, 'hybrid' for questions needing both")


# Planner Signature: Extract constraints from question and retrieved docs
class Planner(dspy.Signature):
    """Extract constraints like date ranges, KPI formulas, categories, and entities from the question and retrieved documents.
    
    IMPORTANT: 
    - If the question mentions a marketing calendar event (e.g., 'Summer Beverages 1997', 'Winter Classics 1997'), 
      look for it in the retrieved_docs and extract the date range (format: YYYY-MM-DD).
    - Extract all mentioned product categories (e.g., 'Beverages', 'Dairy Products').
    - Extract KPI formulas if mentioned (e.g., 'AOV', 'Gross Margin').
    - Extract entity names like campaign names, customer names, etc.
    - Return dates as {start: "YYYY-MM-DD", end: "YYYY-MM-DD"} or empty {} if not found.
    """
    
    question: str = dspy.InputField(desc="The user's question")
    retrieved_docs: str = dspy.InputField(desc="Retrieved document chunks with their IDs. Look for marketing calendar events and their dates here.")
    constraints: str = dspy.OutputField(desc="Extracted constraints in JSON format: {dates: {start: str, end: str}, kpi_formula: str, categories: [str], entities: [str]}. Dates must be in YYYY-MM-DD format.")


# NL→SQL Signature: Generate SQL from natural language
class NLToSQL(dspy.Signature):
    """Generate a SQLite SQL query from a natural language question, using the database schema and extracted constraints.
    
    IMPORTANT SQL RULES:
    - Use BETWEEN for date ranges: WHERE OrderDate BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'
    - Use correct SQL keywords: SELECT, FROM, WHERE, JOIN, GROUP BY, ORDER BY, LIMIT
    - For 'Order Details' table, use quotes: "Order Details" or [Order Details]
    - Use proper JOIN syntax: JOIN TableName ON condition
    - Check table and column names match the schema exactly
    """
    
    question: str = dspy.InputField(desc="The user's question")
    db_schema: str = dspy.InputField(desc="Database schema information")
    constraints: str = dspy.InputField(desc="Extracted constraints (dates, KPIs, categories)")
    sql_query: str = dspy.OutputField(desc="Valid SQLite SQL query. Use table names exactly as in schema. For 'Order Details' use quotes. Use BETWEEN (not BETWEROW) for date ranges.")


# Synthesizer Signature: Produce typed answer with citations
class Synthesizer(dspy.Signature):
    """Synthesize a typed answer from SQL results and retrieved documents, matching the format_hint exactly.
    
    IMPORTANT OUTPUT FORMAT RULES:
    - For format_hint like '{category:str, quantity:int}': Return ONLY valid JSON object, e.g., {"category": "Beverages", "quantity": 1234}
    - For format_hint like 'list[{product:str, revenue:float}]': Return ONLY valid JSON array, e.g., [{"product": "Chai", "revenue": 1234.56}]
    - For format_hint 'int': Return ONLY the integer number, e.g., 14
    - For format_hint 'float': Return ONLY the float number rounded to 2 decimals, e.g., 1234.56
    - DO NOT include explanations, comments, or extra text. Return ONLY the structured data.
    - Extract the answer directly from sql_results if available.
    """
    
    question: str = dspy.InputField(desc="The original question")
    format_hint: str = dspy.InputField(desc="Expected output format (e.g., 'int', 'float', '{category:str, quantity:int}', 'list[{product:str, revenue:float}]')")
    sql_results: str = dspy.InputField(desc="SQL query results in JSON format")
    retrieved_docs: str = dspy.InputField(desc="Retrieved document chunks with IDs")
    final_answer: str = dspy.OutputField(desc="ONLY the structured answer matching format_hint. For objects/lists, return ONLY valid JSON without any explanation. For int/float, return ONLY the number.")
    citations: str = dspy.OutputField(desc="List of citations: DB table names and doc chunk IDs (format: ['Orders', 'kpi_definitions::chunk2'])")


# DSPy Modules
class RouterModule(dspy.Module):
    """Router module using DSPy."""
    
    def __init__(self):
        super().__init__()
        self.router = dspy.ChainOfThought(Router)
    
    def __call__(self, question: str) -> str:
        """Route question to rag, sql, or hybrid."""
        result = self.router(question=question)
        return result.route.lower()
    
    def forward(self, question: str) -> str:
        """Route question to rag, sql, or hybrid."""
        return self.__call__(question)


class PlannerModule(dspy.Module):
    """Planner module to extract constraints."""
    
    def __init__(self):
        super().__init__()
        self.planner = dspy.ChainOfThought(Planner)
    
    def _extract_dates_from_docs(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, str]:
        """Fallback: Extract dates from marketing calendar in retrieved docs."""
        import re
        dates = {}
        
        # Look for marketing calendar events in question
        question_lower = question.lower()
        campaign_patterns = [
            (r"summer beverages 1997", "Summer Beverages 1997"),
            (r"winter classics 1997", "Winter Classics 1997"),
        ]
        
        found_campaign = None
        for pattern, campaign_name in campaign_patterns:
            if re.search(pattern, question_lower, re.IGNORECASE):
                found_campaign = campaign_name
                break
        
        if not found_campaign:
            return dates
        
        # Search in retrieved docs for the campaign dates
        for doc in retrieved_docs:
            content = doc.get("content", "")
            # Look for the campaign name and extract dates
            if found_campaign.lower() in content.lower():
                # Pattern: Dates: YYYY-MM-DD to YYYY-MM-DD
                date_pattern = r"Dates?:\s*(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})"
                match = re.search(date_pattern, content, re.IGNORECASE)
                if match:
                    dates = {"start": match.group(1), "end": match.group(2)}
                    break
        
        return dates
    
    def _extract_categories_from_question(self, question: str) -> List[str]:
        """Extract product categories mentioned in question."""
        import re
        categories = []
        
        # Common categories
        category_keywords = [
            "Beverages", "Dairy Products", "Confections", "Condiments",
            "Grains/Cereals", "Meat/Poultry", "Produce", "Seafood"
        ]
        
        question_lower = question.lower()
        for cat in category_keywords:
            if cat.lower() in question_lower:
                categories.append(cat)
        
        return categories
    
    def _extract_entities_from_question(self, question: str) -> List[str]:
        """Extract entities like campaign names from question."""
        import re
        entities = []
        
        # Look for quoted strings or campaign names
        quoted = re.findall(r"'([^']+)'", question)
        entities.extend(quoted)
        
        # Look for marketing calendar events
        if "summer beverages" in question.lower():
            entities.append("Summer Beverages 1997")
        if "winter classics" in question.lower():
            entities.append("Winter Classics 1997")
        
        return entities
    
    def __call__(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract constraints from question and docs."""
        docs_str = "\n\n".join([
            f"{doc['id']}: {doc['content']}" 
            for doc in retrieved_docs
        ])
        
        result = self.planner(question=question, retrieved_docs=docs_str)
        
        # Parse constraints JSON
        try:
            constraints = json.loads(result.constraints)
        except:
            # Fallback if JSON parsing fails
            constraints = {"dates": {}, "kpi_formula": "", "categories": [], "entities": []}
        
        # Fallback: If dates are empty, try to extract from docs manually
        if not constraints.get("dates") or not constraints["dates"].get("start"):
            extracted_dates = self._extract_dates_from_docs(question, retrieved_docs)
            if extracted_dates:
                constraints["dates"] = extracted_dates
        
        # Fallback: If categories are empty, try to extract from question
        if not constraints.get("categories"):
            extracted_categories = self._extract_categories_from_question(question)
            if extracted_categories:
                constraints["categories"] = extracted_categories
        
        # Fallback: If entities are empty, try to extract from question
        if not constraints.get("entities"):
            extracted_entities = self._extract_entities_from_question(question)
            if extracted_entities:
                constraints["entities"] = extracted_entities
        
        return constraints
    
    def forward(self, question: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Extract constraints from question and docs."""
        return self.__call__(question, retrieved_docs)


class NLToSQLModule(dspy.Module):
    """NL to SQL module using DSPy."""
    
    def __init__(self):
        super().__init__()
        self.sql_generator = dspy.ChainOfThought(NLToSQL)
    
    def __call__(self, question: str, schema: str, constraints: Dict[str, Any]) -> str:
        """Generate SQL query."""
        constraints_str = json.dumps(constraints, indent=2)
        try:
            result = self.sql_generator(
                question=question,
                db_schema=schema,
                constraints=constraints_str
            )
            sql = result.sql_query.strip() if hasattr(result, 'sql_query') else ""
            # If result is empty or invalid, try to extract from reasoning
            if not sql and hasattr(result, 'reasoning'):
                # Try to extract SQL from reasoning field
                import re
                sql_match = re.search(r'SELECT.*?(?:;|$)', result.reasoning, re.IGNORECASE | re.DOTALL)
                if sql_match:
                    sql = sql_match.group(0).strip()
            return sql
        except Exception as e:
            # If DSPy fails, return empty string so executor can handle error
            print(f"[NLToSQLModule] Error generating SQL: {e}")
            return ""
    
    def forward(self, question: str, schema: str, constraints: Dict[str, Any]) -> str:
        """Generate SQL query."""
        return self.__call__(question, schema, constraints)


class SynthesizerModule(dspy.Module):
    """Synthesizer module to produce typed answers."""
    
    def __init__(self):
        super().__init__()
        self.synthesizer = dspy.ChainOfThought(Synthesizer)
    
    def __call__(
        self, 
        question: str, 
        format_hint: str, 
        sql_results: Optional[List[Dict[str, Any]]], 
        retrieved_docs: List[Dict[str, Any]]
    ) -> tuple[str, List[str]]:
        """Synthesize answer and citations."""
        sql_str = json.dumps(sql_results) if sql_results else "[]"
        docs_str = "\n\n".join([
            f"{doc['id']}: {doc['content']}" 
            for doc in retrieved_docs
        ])
        
        result = self.synthesizer(
            question=question,
            format_hint=format_hint,
            sql_results=sql_str,
            retrieved_docs=docs_str
        )
        
        # Parse citations - try multiple formats
        citations = []
        try:
            # Try JSON parsing first
            citations = json.loads(result.citations)
        except:
            try:
                # Try if it's a string representation of list
                if result.citations.startswith('[') and result.citations.endswith(']'):
                    citations = json.loads(result.citations)
                else:
                    # Extract citations from text
                    citations_text = result.citations.strip()
                    # Look for doc chunk IDs (filename::chunkN)
                    import re
                    doc_citations = re.findall(r'[\w_]+::chunk\d+', citations_text)
                    # Look for table names
                    table_names = ["Orders", "Order Details", "Products", "Customers", "Categories"]
                    for table in table_names:
                        if table in citations_text or f'"{table}"' in citations_text:
                            citations.append(table)
                    citations.extend(doc_citations)
            except:
                # Fallback: extract from retrieved_docs
                citations = [doc.get("id", "") for doc in retrieved_docs if doc.get("id")]
        
        return result.final_answer, citations
    
    def forward(
        self, 
        question: str, 
        format_hint: str, 
        sql_results: Optional[List[Dict[str, Any]]], 
        retrieved_docs: List[Dict[str, Any]]
    ) -> tuple[str, List[str]]:
        """Synthesize answer and citations."""
        return self.__call__(question, format_hint, sql_results, retrieved_docs)

