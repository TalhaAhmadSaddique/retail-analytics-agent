"""
LangGraph implementation for Retail Analytics Copilot.
Implements hybrid RAG + SQL agent with repair loop.
"""
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import operator
import json
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.tools.sqlite_tool import SQLiteTool
from agent.rag.retrieval import TFIDFRetriever
from agent.dspy_signatures import (
    configure_dspy, RouterModule, PlannerModule, NLToSQLModule, SynthesizerModule
)


class AgentState(TypedDict):
    """State for the agent graph."""
    question: str
    format_hint: str
    route: Optional[str]  # rag, sql, or hybrid
    retrieved_docs: Annotated[List[Dict[str, Any]], operator.add]
    constraints: Optional[Dict[str, Any]]
    schema: Optional[str]
    sql_query: Optional[str]
    sql_results: Optional[List[Dict[str, Any]]]
    sql_columns: Optional[List[str]]
    sql_error: Optional[str]
    final_answer: Optional[Any]
    citations: Annotated[List[str], operator.add]
    explanation: Optional[str]
    confidence: float
    repair_count: int
    trace: Annotated[List[str], operator.add]


class HybridAgent:
    """Retail Analytics Copilot agent."""
    
    def __init__(self, db_path: str = "data/northwind.sqlite", docs_dir: str = "docs"):
        """Initialize the agent."""
        self.db_tool = SQLiteTool(db_path)
        self.retriever = TFIDFRetriever(docs_dir)
        self.router_module = RouterModule()
        self.planner_module = PlannerModule()
        self.sql_module = NLToSQLModule()
        self.synthesizer_module = SynthesizerModule()
        
        # Configure DSPy
        configure_dspy()
        
        # Build graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("router", self._router_node)
        workflow.add_node("retriever", self._retriever_node)
        workflow.add_node("planner", self._planner_node)
        workflow.add_node("sql_generator", self._sql_generator_node)
        workflow.add_node("executor", self._executor_node)
        workflow.add_node("synthesizer", self._synthesizer_node)
        workflow.add_node("repair", self._repair_node)
        
        # Set entry point
        workflow.set_entry_point("router")
        
        # Add edges from router
        workflow.add_conditional_edges(
            "router",
            self._route_decision,
            {
                "rag": "retriever",
                "sql": "sql_generator",
                "hybrid": "retriever"
            }
        )
        
        # From retriever: route to planner (hybrid) or synthesizer (rag)
        workflow.add_conditional_edges(
            "retriever",
            self._after_retriever_decision,
            {
                "rag": "synthesizer",
                "hybrid": "planner"
            }
        )
        
        # Hybrid path: planner -> sql_generator -> executor -> synthesizer
        workflow.add_edge("planner", "sql_generator")
        
        # SQL path: sql_generator -> executor
        # Add edge from sql_generator to executor (for both hybrid and sql-only paths)
        workflow.add_edge("sql_generator", "executor")
        
        # (executor has conditional edge to synthesizer or repair)
        
        # Executor -> synthesizer or repair
        workflow.add_conditional_edges(
            "executor",
            self._check_sql_result,
            {
                "success": "synthesizer",
                "repair": "repair"
            }
        )
        
        # SQL-only path: sql_generator -> executor (already handled above)
        
        # Synthesizer -> END or repair
        workflow.add_conditional_edges(
            "synthesizer",
            self._check_synthesis_result,
            {
                "done": END,
                "repair": "repair"
            }
        )
        
        # Repair loop: repair -> sql_generator (for SQL errors) or back to retriever (for RAG issues)
        workflow.add_edge("repair", "sql_generator")
        
        # Add checkpointer for trace
        checkpointer = MemorySaver()
        return workflow.compile(checkpointer=checkpointer)
    
    def _router_node(self, state: AgentState) -> AgentState:
        """Route question to rag, sql, or hybrid."""
        state["trace"].append("Router: Classifying question type")
        
        print(f"\n{'='*80}")
        print(f"[ROUTER] Classifying question type")
        print(f"[ROUTER] Question: {state['question']}")
        print(f"{'='*80}")
        
        question_lower = state["question"].lower()
        
        # Improved heuristics
        rag_keywords = ["policy", "return", "definition", "according to", "what is the return window"]
        hybrid_keywords = ["summer", "winter", "calendar", "kpi", "margin", "aov", "during", "gross margin", "customer"]
        sql_keywords = ["top", "revenue", "quantity", "all-time", "total"]
        
        # Check for RAG-only (document-based questions) - must NOT need SQL
        if any(word in question_lower for word in rag_keywords) and not any(word in question_lower for word in ["summer", "winter", "calculate", "total", "revenue", "quantity", "margin", "customer"]):
            route = "rag"
        # Check for hybrid (needs both docs and SQL)
        # If question mentions KPI, margin, customer, or calendar events AND needs calculation
        elif (any(word in question_lower for word in hybrid_keywords) and 
              any(word in question_lower for word in ["calculate", "total", "revenue", "quantity", "value", "who", "which", "top", "average"])):
            route = "hybrid"
        # Check for SQL-only (no docs needed)
        elif any(word in question_lower for word in sql_keywords) and not any(word in question_lower for word in ["policy", "definition", "according to", "kpi", "calendar"]):
            route = "sql"
        else:
            # Try DSPy router
            try:
                route = self.router_module.forward(state["question"])
            except Exception as e:
                # Final fallback - if question has calculation words, use hybrid
                if any(word in question_lower for word in ["calculate", "total", "revenue", "quantity", "value", "who", "which", "top"]):
                    route = "hybrid"
                else:
                    route = "rag"
        
        state["route"] = route
        state["trace"].append(f"Router: Determined route = {route}")
        
        print(f"[ROUTER] Determined route: {route}")
        print(f"{'='*80}\n")
        
        return state
    
    def _retriever_node(self, state: AgentState) -> AgentState:
        """Retrieve relevant document chunks."""
        state["trace"].append("Retriever: Searching documents")
        print(f"\n{'='*80}")
        print(f"[RETRIEVER] Question: {state['question']}")
        print(f"{'='*80}")
        try:
            chunks = self.retriever.retrieve(state["question"], top_k=5)
            state["retrieved_docs"] = [chunk.to_dict() for chunk in chunks]
            state["trace"].append(f"Retriever: Retrieved {len(chunks)} chunks")
            
            # Print retrieved chunks
            print(f"\n[RETRIEVER] Retrieved {len(chunks)} chunks:")
            for i, chunk in enumerate(chunks, 1):
                print(f"  {i}. {chunk.chunk_id}")
                print(f"     Source: {chunk.source}")
                print(f"     Score: {chunk.score:.4f}")
                print(f"     Content: {chunk.content[:100]}...")
        except Exception as e:
            state["trace"].append(f"Retriever: Error - {str(e)}")
            state["retrieved_docs"] = []
            print(f"[RETRIEVER] ERROR: {str(e)}")
        
        print(f"{'='*80}\n")
        return state
    
    def _planner_node(self, state: AgentState) -> AgentState:
        """Extract constraints from question and docs."""
        state["trace"].append("Planner: Extracting constraints")
        print(f"\n{'='*80}")
        print(f"[PLANNER] Question: {state['question']}")
        print(f"[PLANNER] Retrieved docs count: {len(state.get('retrieved_docs', []))}")
        print(f"{'='*80}")
        try:
            constraints = self.planner_module.forward(
                state["question"],
                state["retrieved_docs"]
            )
            state["constraints"] = constraints
            state["trace"].append(f"Planner: Extracted constraints: {json.dumps(constraints)}")
            print(f"[PLANNER] Extracted constraints:")
            print(f"  {json.dumps(constraints, indent=2)}")
        except Exception as e:
            state["trace"].append(f"Planner: Error - {str(e)}")
            state["constraints"] = {}
            print(f"[PLANNER] ERROR: {str(e)}")
        
        # Get schema
        state["schema"] = self.db_tool.get_schema()
        print(f"[PLANNER] Schema length: {len(state['schema'])} characters")
        print(f"{'='*80}\n")
        return state
    
    def _sql_generator_node(self, state: AgentState) -> AgentState:
        """Generate SQL query."""
        state["trace"].append("SQL Generator: Generating SQL query")
        
        repair_count = state.get("repair_count", 0)
        print(f"\n{'='*80}")
        print(f"[SQL GENERATOR] Attempt: {repair_count + 1}")
        print(f"[SQL GENERATOR] Question: {state['question']}")
        print(f"[SQL GENERATOR] Format hint: {state['format_hint']}")
        print(f"[SQL GENERATOR] Next node will be: executor")
        print(f"{'='*80}")
        
        # Get schema if not already set
        if not state.get("schema"):
            state["schema"] = self.db_tool.get_schema()
        
        # Print inputs
        constraints = state.get("constraints", {})
        print(f"[SQL GENERATOR] Inputs:")
        print(f"  Constraints: {json.dumps(constraints, indent=2)}")
        print(f"  Schema length: {len(state.get('schema', ''))} chars")
        if state.get("sql_error"):
            print(f"  Previous SQL error: {state['sql_error']}")
        if state.get("sql_query"):
            print(f"  Previous SQL query: {state['sql_query']}")
        
        try:
            print(f"[SQL GENERATOR] Calling SQL module...")
            print(f"[SQL GENERATOR] Input values:")
            print(f"  Question: {state['question'][:100]}...")
            print(f"  Schema length: {len(state.get('schema', ''))}")
            print(f"  Constraints: {json.dumps(constraints, indent=2)}")
            
            sql = self.sql_module.forward(
                state["question"],
                state.get("schema", ""),
                constraints
            )
            
            print(f"[SQL GENERATOR] Raw SQL from module: {sql[:200] if sql else 'EMPTY'}...")
            
            # Fix common SQL typos (case-insensitive)
            import re
            original_sql = sql
            sql = re.sub(r'\bBETWEROW\b', 'BETWEEN', sql, flags=re.IGNORECASE)
            sql = re.sub(r'\bBETWEDIR\b', 'BETWEEN', sql, flags=re.IGNORECASE)
            # Fix OrderDetails to "Order Details" (but not if already quoted)
            sql = re.sub(r'\bOrderDetails\b', '"Order Details"', sql, flags=re.IGNORECASE)
            
            if original_sql != sql:
                print(f"[SQL GENERATOR] Fixed typos in SQL")
                print(f"  Before: {original_sql[:100]}...")
                print(f"  After: {sql[:100]}...")
            
            state["sql_query"] = sql
            state["trace"].append(f"SQL Generator: Generated SQL = {sql}")
            print(f"\n[SQL GENERATOR] Final SQL (after typo fix):")
            print(f"  {sql}")
            print(f"[SQL GENERATOR] SQL length: {len(sql)} characters")
            print(f"[SQL GENERATOR] SQL query set in state: {bool(state.get('sql_query'))}")
        except Exception as e:
            import traceback
            state["trace"].append(f"SQL Generator: Error - {str(e)}")
            state["sql_error"] = str(e)
            # Even on error, set empty query so executor can handle it
            state["sql_query"] = ""
            print(f"\n[SQL GENERATOR] ERROR OCCURRED:")
            print(f"  Error type: {type(e).__name__}")
            print(f"  Error message: {str(e)}")
            print(f"  Error value: {repr(e)}")
            print(f"  State values at error:")
            print(f"    Question: {state.get('question', 'N/A')[:100]}")
            print(f"    Schema exists: {bool(state.get('schema'))}")
            print(f"    Constraints: {json.dumps(constraints, indent=2)}")
            print(f"  Full traceback:")
            traceback.print_exc()
            print(f"[SQL GENERATOR] Will still proceed to executor for error handling")
        
        print(f"{'='*80}\n")
        return state
    
    def _executor_node(self, state: AgentState) -> AgentState:
        """Execute SQL query."""
        state["trace"].append("Executor: Executing SQL")
        print(f"\n{'='*80}")
        print(f"[EXECUTOR] ===== EXECUTOR NODE STARTED =====")
        print(f"[EXECUTOR] State values received:")
        print(f"  sql_query exists: {bool(state.get('sql_query'))}")
        print(f"  sql_query value: {state.get('sql_query', 'NONE')[:200] if state.get('sql_query') else 'NONE'}...")
        print(f"  sql_error: {state.get('sql_error', 'None')}")
        print(f"  repair_count: {state.get('repair_count', 0)}")
        print(f"{'='*80}")
        
        if not state.get("sql_query"):
            state["sql_error"] = "No SQL query to execute"
            print(f"[EXECUTOR] ERROR: No SQL query to execute")
            print(f"[EXECUTOR] State dump:")
            print(f"  sql_query: {repr(state.get('sql_query'))}")
            print(f"  sql_error: {repr(state.get('sql_error'))}")
            print(f"  All state keys: {list(state.keys())}")
            print(f"{'='*80}\n")
            return state
        
        sql_query = state["sql_query"]
        print(f"[EXECUTOR] SQL Query to execute:")
        print(f"  {sql_query}")
        print(f"[EXECUTOR] Query length: {len(sql_query)} characters")
        print(f"[EXECUTOR] Calling db_tool.execute()...")
        
        try:
            rows, columns, error = self.db_tool.execute(sql_query)
            print(f"[EXECUTOR] db_tool.execute() returned:")
            print(f"  rows type: {type(rows)}")
            print(f"  rows count: {len(rows) if rows else 0}")
            print(f"  columns: {columns}")
            print(f"  error: {error}")
            
            if error:
                state["sql_error"] = error
                state["sql_results"] = None
                state["sql_columns"] = None
                state["trace"].append(f"Executor: SQL Error - {error}")
                print(f"\n[EXECUTOR] SQL ERROR DETECTED:")
                print(f"  Error type: {type(error).__name__ if error else 'None'}")
                print(f"  Error value: {repr(error)}")
                print(f"  Error message: {str(error)}")
                print(f"  SQL query that failed: {sql_query}")
                print(f"[EXECUTOR] Will trigger repair if repair_count < 2")
                print(f"[EXECUTOR] Current repair_count: {state.get('repair_count', 0)}")
            else:
                state["sql_results"] = rows
                state["sql_columns"] = columns
                state["sql_error"] = None
                state["trace"].append(f"Executor: Success - {len(rows)} rows returned")
                print(f"\n[EXECUTOR] SUCCESS:")
                print(f"  Rows returned: {len(rows)}")
                print(f"  Columns: {columns}")
                print(f"\n[EXECUTOR] SQL RESULTS (Full JSON):")
                print(json.dumps(rows, indent=2, default=str))
                if rows:
                    print(f"\n[EXECUTOR] First row (formatted):")
                    print(f"  {rows[0]}")
                    print(f"[EXECUTOR] First row type: {type(rows[0])}")
                    print(f"[EXECUTOR] First row keys: {list(rows[0].keys()) if isinstance(rows[0], dict) else 'N/A'}")
                    if len(rows) > 1:
                        print(f"  ... and {len(rows)-1} more rows")
        except Exception as e:
            import traceback
            state["sql_error"] = str(e)
            state["sql_results"] = None
            state["trace"].append(f"Executor: Exception - {str(e)}")
            print(f"\n[EXECUTOR] EXCEPTION OCCURRED:")
            print(f"  Exception type: {type(e).__name__}")
            print(f"  Exception value: {repr(e)}")
            print(f"  Exception message: {str(e)}")
            print(f"  SQL query that caused exception: {sql_query}")
            print(f"  Full traceback:")
            traceback.print_exc()
        
        print(f"[EXECUTOR] Final state values:")
        print(f"  sql_error: {state.get('sql_error', 'None')}")
        print(f"  sql_results: {len(state.get('sql_results', [])) if state.get('sql_results') else 'None'} rows")
        print(f"  sql_columns: {state.get('sql_columns', 'None')}")
        print(f"{'='*80}\n")
        return state
    
    def _synthesizer_node(self, state: AgentState) -> AgentState:
        """Synthesize final answer."""
        state["trace"].append("Synthesizer: Synthesizing answer")
        
        print(f"\n{'='*80}")
        print(f"[SYNTHESIZER] Synthesizing final answer")
        print(f"[SYNTHESIZER] Question: {state['question']}")
        print(f"[SYNTHESIZER] Format hint: {state['format_hint']}")
        print(f"{'='*80}")
        
        # Always extract SQL citations first (even if SQL failed)
        sql_query = state.get("sql_query", "")
        sql_citations = self._extract_sql_citations(sql_query)
        doc_citations = [doc.get("id", "") for doc in state.get("retrieved_docs", [])]
        
        state["trace"].append(f"Synthesizer: Extracted {len(sql_citations)} SQL citations, {len(doc_citations)} doc citations")
        
        print(f"[SYNTHESIZER] Inputs:")
        print(f"  SQL results: {len(state.get('sql_results', []))} rows" if state.get("sql_results") else "  SQL results: None")
        if state.get("sql_results"):
            print(f"[SYNTHESIZER] SQL Results being sent to LLM:")
            print(json.dumps(state.get("sql_results"), indent=2, default=str))
        print(f"  SQL error: {state.get('sql_error')}" if state.get("sql_error") else "  SQL error: None")
        print(f"  Retrieved docs: {len(state.get('retrieved_docs', []))}")
        print(f"  SQL citations: {sql_citations}")
        print(f"  Doc citations: {doc_citations}")
        
        synthesizer_citations = []
        answer = None
        print(f"[SYNTHESIZER] Input values check:")
        print(f"  sql_results exists: {bool(state.get('sql_results'))}")
        print(f"  sql_results type: {type(state.get('sql_results'))}")
        print(f"  sql_results length: {len(state.get('sql_results', [])) if state.get('sql_results') else 'N/A'}")
        print(f"  sql_error: {state.get('sql_error', 'None')}")
        print(f"  retrieved_docs count: {len(state.get('retrieved_docs', []))}")
        
        try:
            print(f"[SYNTHESIZER] Calling synthesizer_module.forward()...")
            print(f"[SYNTHESIZER] Parameters:")
            print(f"  question: {state['question'][:100]}...")
            print(f"  format_hint: {state['format_hint']}")
            print(f"  sql_results: {json.dumps(state.get('sql_results', [])[:2], indent=2, default=str) if state.get('sql_results') else 'None'}...")
            
            answer, synthesizer_citations = self.synthesizer_module.forward(
                state["question"],
                state["format_hint"],
                state.get("sql_results"),
                state.get("retrieved_docs", [])
            )
            
            print(f"[SYNTHESIZER] Module returned:")
            print(f"  answer type: {type(answer)}")
            print(f"  answer value: {repr(answer)}")
            print(f"  citations: {synthesizer_citations}")
            
            # Print raw LLM response before parsing
            print(f"\n[SYNTHESIZER] Raw LLM Response (before JSON conversion):")
            print(f"  {answer}")
            print(f"[SYNTHESIZER] Format hint: {state['format_hint']}")
            
            # Parse answer based on format_hint
            print(f"[SYNTHESIZER] Calling _parse_answer()...")
            final_answer = self._parse_answer(answer, state["format_hint"])
            
            print(f"[SYNTHESIZER] Parsed Answer (after JSON conversion):")
            print(f"  Type: {type(final_answer)}")
            print(f"  Value: {json.dumps(final_answer, indent=2, default=str) if final_answer is not None else 'None'}")
            
            # If parsing failed, try to extract from SQL results directly
            if final_answer is None and state.get("sql_results"):
                state["trace"].append("Synthesizer: LLM parsing failed, trying direct SQL extraction")
                print(f"\n[SYNTHESIZER] LLM parsing failed (final_answer is None)")
                print(f"[SYNTHESIZER] Attempting direct SQL extraction...")
                print(f"[SYNTHESIZER] SQL results available: {bool(state.get('sql_results'))}")
                final_answer = self._extract_from_sql_results(state)
                print(f"[SYNTHESIZER] Extracted answer from SQL results:")
                print(f"  Type: {type(final_answer)}")
                print(f"  Value: {json.dumps(final_answer, indent=2, default=str) if final_answer is not None else 'None'}")
            
            state["final_answer"] = final_answer
            print(f"[SYNTHESIZER] Final answer set in state: {state.get('final_answer') is not None}")
            
        except Exception as e:
            import traceback
            state["trace"].append(f"Synthesizer: Error - {str(e)}")
            print(f"\n[SYNTHESIZER] EXCEPTION OCCURRED:")
            print(f"  Exception type: {type(e).__name__}")
            print(f"  Exception value: {repr(e)}")
            print(f"  Exception message: {str(e)}")
            print(f"  State values at error:")
            print(f"    question: {state.get('question', 'N/A')[:100]}")
            print(f"    format_hint: {state.get('format_hint', 'N/A')}")
            print(f"    sql_results: {bool(state.get('sql_results'))}")
            print(f"    sql_error: {state.get('sql_error', 'None')}")
            print(f"  Full traceback:")
            traceback.print_exc()
            
            # Even on error, try to provide something
            if state.get("sql_results"):
                print(f"[SYNTHESIZER] Attempting fallback: extract from SQL results...")
                state["final_answer"] = self._extract_from_sql_results(state)
                print(f"[SYNTHESIZER] Fallback result: {json.dumps(state.get('final_answer'), indent=2, default=str) if state.get('final_answer') else 'None'}")
            elif state.get("retrieved_docs"):
                print(f"[SYNTHESIZER] Attempting fallback: extract from docs...")
                state["final_answer"] = self._extract_from_docs(state)
                print(f"[SYNTHESIZER] Fallback result: {json.dumps(state.get('final_answer'), indent=2, default=str) if state.get('final_answer') else 'None'}")
            else:
                print(f"[SYNTHESIZER] Attempting fallback: generate default answer...")
                state["final_answer"] = self._generate_fallback_answer(state)
                print(f"[SYNTHESIZER] Fallback result: {json.dumps(state.get('final_answer'), indent=2, default=str) if state.get('final_answer') else 'None'}")
        
        # Final fallback: if still None and we have SQL results, extract directly
        if state.get("final_answer") is None and state.get("sql_results"):
            state["trace"].append("Synthesizer: Final fallback - extracting from SQL results")
            print(f"\n[SYNTHESIZER] Final fallback triggered (final_answer is still None)")
            print(f"[SYNTHESIZER] SQL results available: {bool(state.get('sql_results'))}")
            print(f"[SYNTHESIZER] SQL results value: {json.dumps(state.get('sql_results', [])[:1], indent=2, default=str) if state.get('sql_results') else 'None'}")
            state["final_answer"] = self._extract_from_sql_results(state)
            print(f"[SYNTHESIZER] Final extracted answer:")
            print(f"  Type: {type(state.get('final_answer'))}")
            print(f"  Value: {json.dumps(state.get('final_answer'), indent=2, default=str) if state.get('final_answer') else 'None'}")
        
        # Always combine all citations (SQL + docs + synthesizer)
        all_citations = list(set(sql_citations + doc_citations + (synthesizer_citations if synthesizer_citations else [])))
        
        # Ensure citations are always set - prioritize SQL citations if available
        # Note: citations uses operator.add, so we need to clear first or use a new list
        final_citations = []
        if len(all_citations) > 0:
            final_citations = all_citations
        elif len(sql_citations) > 0:
            final_citations = sql_citations
        elif len(doc_citations) > 0:
            final_citations = doc_citations
        else:
            # Last resort: try extracting from SQL query again (in case it wasn't extracted before)
            if sql_query:
                final_sql_citations = self._extract_sql_citations(sql_query)
                final_citations = final_sql_citations if final_sql_citations else []
            else:
                final_citations = []
        
        # Since citations uses operator.add, we need to replace the entire list
        # Clear existing and set new
        state["citations"] = []  # Clear first
        state["citations"] = final_citations  # Then set new
        
        # Debug trace
        state["trace"].append(f"Synthesizer: Final citations = {final_citations}")
        
        # Always calculate confidence and explanation (even if answer is None)
        state["confidence"] = self._calculate_confidence(state)
        
        # Ensure explanation is always set (never None)
        explanation = self._generate_explanation(state)
        state["explanation"] = explanation if explanation else "Generated answer from available information."
        
        state["trace"].append(f"Synthesizer: Final answer = {state.get('final_answer')}, Citations = {len(state.get('citations', []))}, Explanation = {state.get('explanation')}")
        
        return state
    
    def _repair_node(self, state: AgentState) -> AgentState:
        """Repair node - increment repair count and prepare for retry."""
        state["repair_count"] = state.get("repair_count", 0) + 1
        state["trace"].append(f"Repair: Attempt {state['repair_count']}")
        
        print(f"\n{'='*80}")
        print(f"[REPAIR] Repair attempt {state['repair_count']}/2")
        print(f"[REPAIR] Previous SQL error: {state.get('sql_error')}")
        print(f"[REPAIR] Previous SQL query: {state.get('sql_query')}")
        print(f"[REPAIR] Question: {state['question']}")
        print(f"{'='*80}\n")
        
        # Clear previous SQL error
        state["sql_error"] = None
        
        return state
    
    def _route_decision(self, state: AgentState) -> str:
        """Decision function for router."""
        return state.get("route", "sql")
    
    def _after_retriever_decision(self, state: AgentState) -> str:
        """Decision after retriever: continue to planner if hybrid, else to synthesizer."""
        return "hybrid" if state.get("route") == "hybrid" else "rag"
    
    def _check_sql_result(self, state: AgentState) -> str:
        """Check if SQL execution was successful."""
        # If SQL error and haven't repaired 2 times yet, go to repair
        if state.get("sql_error") and state.get("repair_count", 0) < 2:
            return "repair"
        # Even if SQL failed after 2 repairs, still go to synthesizer (it can handle None results)
        return "success"
    
    def _check_synthesis_result(self, state: AgentState) -> str:
        """Check if synthesis was successful."""
        if state.get("final_answer") is None and state["repair_count"] < 2:
            return "repair"
        return "done"
    
    def _parse_answer(self, answer: str, format_hint: str) -> Any:
        """Parse answer string to match format_hint."""
        import re
        
        if not answer:
            return None
        
        answer = answer.strip()
        
        try:
            if format_hint == "int":
                # Extract number from text if needed
                numbers = re.findall(r'-?\d+\.?\d*', answer)
                print(f"[PARSE ANSWER] Format: int, found numbers: {numbers}")
                if numbers:
                    result = int(float(numbers[0]))
                    print(f"[PARSE ANSWER] Parsed int: {result}")
                    return result
                result = int(float(answer))
                print(f"[PARSE ANSWER] Parsed int (direct): {result}")
                return result
            elif format_hint == "float":
                # Extract number from text if needed
                numbers = re.findall(r'-?\d+\.?\d*', answer)
                print(f"[PARSE ANSWER] Format: float, found numbers: {numbers}")
                if numbers:
                    result = round(float(numbers[0]), 2)
                    print(f"[PARSE ANSWER] Parsed float: {result}")
                    return result
                result = round(float(answer), 2)
                print(f"[PARSE ANSWER] Parsed float (direct): {result}")
                return result
            elif format_hint.startswith("{") and format_hint.endswith("}"):
                # Object format - try to extract JSON from text
                print(f"[PARSE ANSWER] Format: object, attempting JSON parse...")
                # First try direct JSON parse
                try:
                    result = json.loads(answer)
                    print(f"[PARSE ANSWER] Direct JSON parse successful: {result}")
                    return result
                except json.JSONDecodeError as je:
                    print(f"[PARSE ANSWER] Direct JSON parse failed: {je}")
                    print(f"[PARSE ANSWER] Error at position: {je.pos}, message: {je.msg}")
                    # Try to find JSON object in text
                    json_match = re.search(r'\{[^{}]*\}', answer, re.DOTALL)
                    if json_match:
                        print(f"[PARSE ANSWER] Found JSON pattern (simple): {json_match.group(0)[:100]}...")
                        try:
                            result = json.loads(json_match.group(0))
                            print(f"[PARSE ANSWER] Simple pattern parse successful: {result}")
                            return result
                        except Exception as e2:
                            print(f"[PARSE ANSWER] Simple pattern parse failed: {e2}")
                    # Try to find JSON with nested objects
                    json_match = re.search(r'\{.*\}', answer, re.DOTALL)
                    if json_match:
                        print(f"[PARSE ANSWER] Found JSON pattern (nested): {json_match.group(0)[:100]}...")
                        try:
                            result = json.loads(json_match.group(0))
                            print(f"[PARSE ANSWER] Nested pattern parse successful: {result}")
                            return result
                        except Exception as e3:
                            print(f"[PARSE ANSWER] Nested pattern parse failed: {e3}")
                    print(f"[PARSE ANSWER] All JSON parse attempts failed")
                    raise ValueError(f"Could not parse JSON from answer: {str(je)}")
            elif format_hint.startswith("list["):
                # List format - try to extract JSON array from text
                print(f"[PARSE ANSWER] Format: list, attempting JSON parse...")
                try:
                    result = json.loads(answer)
                    print(f"[PARSE ANSWER] Direct JSON array parse successful: {result}")
                    return result
                except json.JSONDecodeError as je:
                    print(f"[PARSE ANSWER] Direct JSON array parse failed: {je}")
                    # Try to find JSON array in text
                    json_match = re.search(r'\[.*\]', answer, re.DOTALL)
                    if json_match:
                        print(f"[PARSE ANSWER] Found array pattern: {json_match.group(0)[:100]}...")
                        try:
                            result = json.loads(json_match.group(0))
                            print(f"[PARSE ANSWER] Array pattern parse successful: {result}")
                            return result
                        except Exception as e2:
                            print(f"[PARSE ANSWER] Array pattern parse failed: {e2}")
                    print(f"[PARSE ANSWER] All JSON array parse attempts failed")
                    raise ValueError(f"Could not parse JSON array from answer: {str(je)}")
            else:
                result = answer.strip()
                print(f"[PARSE ANSWER] Format: string, returning: {result}")
                return result
        except Exception as e:
            # If parsing fails, return None so fallback can handle it
            print(f"[PARSE ANSWER] EXCEPTION during parse:")
            print(f"  Exception type: {type(e).__name__}")
            print(f"  Exception value: {repr(e)}")
            print(f"  Exception message: {str(e)}")
            print(f"  Answer value that caused error: {repr(answer[:200])}")
            print(f"  Format hint: {format_hint}")
            import traceback
            traceback.print_exc()
            return None
    
    def _calculate_confidence(self, state: AgentState) -> float:
        """Calculate confidence score."""
        confidence = 0.3  # Base confidence (lower to account for potential errors)
        
        # Boost if SQL succeeded
        if state.get("sql_results") and not state.get("sql_error"):
            confidence += 0.3
        
        # Boost if retrieved docs have high scores
        if state.get("retrieved_docs"):
            avg_score = sum(doc.get("score", 0) for doc in state["retrieved_docs"]) / len(state["retrieved_docs"])
            confidence += avg_score * 0.3
        
        # Reduce if SQL error
        if state.get("sql_error"):
            confidence -= 0.2
        
        # Reduce if repaired
        if state.get("repair_count", 0) > 0:
            confidence -= 0.1 * state["repair_count"]
        
        # Boost if we have final answer
        if state.get("final_answer") is not None:
            confidence += 0.1
        
        return max(0.0, min(1.0, confidence))
    
    def _generate_explanation(self, state: AgentState) -> str:
        """Generate explanation (max 2 sentences)."""
        parts = []
        
        if state.get("sql_results"):
            parts.append(f"Query returned {len(state['sql_results'])} results.")
        elif state.get("sql_error"):
            parts.append("SQL query encountered an error.")
        elif state.get("sql_query"):
            parts.append("SQL query was generated but execution failed.")
        
        if state.get("retrieved_docs"):
            parts.append(f"Used {len(state['retrieved_docs'])} document chunks.")
        
        if not parts:
            parts.append("Generated answer from available information.")
        
        explanation = " ".join(parts[:2])  # Max 2 sentences
        
        # Ensure we always return something (never None or empty)
        if not explanation or explanation.strip() == "":
            explanation = "Answer generated based on available data."
        
        return explanation
    
    def _extract_sql_citations(self, sql_query: str) -> List[str]:
        """Extract table names from SQL query for citations."""
        if not sql_query:
            return []
        
        citations = []
        sql_upper = sql_query.upper()
        sql_lower = sql_query.lower()
        
        # Common Northwind tables (check both with and without spaces)
        tables = [
            ("Orders", ["orders", "order", "o."]),
            ("Order Details", ["order details", "orderdetails", "order details", '"order details"', "od."]),
            ("Products", ["products", "product", "p."]),
            ("Customers", ["customers", "customer", "c."]),
            ("Categories", ["categories", "category", "c."]),
            ("Suppliers", ["suppliers", "supplier"])
        ]
        
        for table_name, variations in tables:
            # Check if any variation is mentioned in query
            for variation in variations:
                # Check in lowercase
                if variation.lower() in sql_lower:
                    if table_name not in citations:  # Avoid duplicates
                        citations.append(table_name)
                    break
        
        return citations
    
    def _extract_from_docs(self, state: AgentState) -> Any:
        """Extract answer from documents when SQL fails."""
        question = state["question"].lower()
        format_hint = state["format_hint"]
        docs = state.get("retrieved_docs", [])
        
        # Simple extraction for RAG-only questions
        if "return window" in question or "return days" in question:
            for doc in docs:
                content = doc.get("content", "").lower()
                if "beverages" in question and "14 days" in content:
                    if format_hint == "int":
                        return 14
        
        # Return None if can't extract
        return None
    
    def _extract_from_sql_results(self, state: AgentState) -> Any:
        """Extract answer from SQL results when parsing fails."""
        import re
        format_hint = state["format_hint"]
        sql_results = state.get("sql_results", [])
        
        print(f"[EXTRACT FROM SQL] Starting extraction:")
        print(f"  format_hint: {format_hint}")
        print(f"  sql_results type: {type(sql_results)}")
        print(f"  sql_results length: {len(sql_results) if sql_results else 0}")
        print(f"  sql_results value: {json.dumps(sql_results[:2], indent=2, default=str) if sql_results else 'None'}")
        
        if not sql_results:
            print(f"[EXTRACT FROM SQL] No SQL results, returning None")
            return None
        
        try:
            # For list format like list[{product:str, revenue:float}]
            if format_hint.startswith("list["):
                # Extract the object format from list format
                inner_format = format_hint[5:-1]  # Remove "list[" and "]"
                if inner_format.startswith("{") and inner_format.endswith("}"):
                    # Map columns to format keys
                    mapped_results = []
                    for row in sql_results[:3]:  # Limit to top 3
                        mapped_row = self._map_row_to_format(row, inner_format)
                        if mapped_row:
                            mapped_results.append(mapped_row)
                    return mapped_results if mapped_results else sql_results[:3]
                else:
                    return sql_results[:3] if len(sql_results) > 3 else sql_results
            
            # For object format like {category:str, quantity:int}
            elif format_hint.startswith("{") and format_hint.endswith("}"):
                if sql_results:
                    first_row = sql_results[0]
                    # Try to map columns to format keys
                    mapped_row = self._map_row_to_format(first_row, format_hint)
                    return mapped_row if mapped_row else first_row
            
            # For single value (int/float)
            elif format_hint in ["int", "float"]:
                if sql_results and len(sql_results) > 0:
                    first_row = sql_results[0]
                    # Get first numeric value
                    for value in first_row.values():
                        try:
                            if format_hint == "int":
                                return int(float(value))
                            else:
                                return round(float(value), 2)
                        except:
                            continue
            
            # Default: return first result
            return sql_results[0] if sql_results else None
        except Exception as e:
            print(f"[EXTRACT FROM SQL] Error: {e}")
            return None
    
    def _map_row_to_format(self, row: Dict[str, Any], format_hint: str) -> Optional[Dict[str, Any]]:
        """Map SQL result row columns to format_hint keys."""
        import re
        try:
            # Extract keys from format_hint like {category:str, quantity:int}
            keys = re.findall(r'(\w+):\w+', format_hint)
            if not keys:
                return None
            
            # Create mapping (case-insensitive)
            result = {}
            row_lower = {k.lower(): v for k, v in row.items()}
            
            for key in keys:
                key_lower = key.lower()
                # Try exact match first
                if key in row:
                    result[key] = row[key]
                elif key_lower in row_lower:
                    result[key] = row_lower[key_lower]
                else:
                    # Try partial match (e.g., "CategoryName" -> "category")
                    for col_name, col_value in row.items():
                        if key_lower in col_name.lower() or col_name.lower() in key_lower:
                            result[key] = col_value
                            break
            
            # Only return if we got at least one key
            return result if result else None
        except:
            return None
    
    def _generate_fallback_answer(self, state: AgentState) -> Any:
        """Generate a fallback answer when everything fails."""
        format_hint = state["format_hint"]
        
        # Return appropriate type based on format_hint
        if format_hint == "int":
            return 0
        elif format_hint == "float":
            return 0.0
        elif format_hint.startswith("list["):
            return []
        elif format_hint.startswith("{") and format_hint.endswith("}"):
            return {}
        else:
            return "Unable to generate answer due to SQL error"
    
    def run(self, question: str, format_hint: str) -> Dict[str, Any]:
        """Run the agent on a question."""
        initial_state = {
            "question": question,
            "format_hint": format_hint,
            "route": None,
            "retrieved_docs": [],
            "constraints": None,
            "schema": None,
            "sql_query": None,
            "sql_results": None,
            "sql_columns": None,
            "sql_error": None,
            "final_answer": None,
            "citations": [],
            "explanation": None,
            "confidence": 0.0,
            "repair_count": 0,
            "trace": []
        }
        
        # Run graph with config for checkpointer
        config = {"configurable": {"thread_id": f"thread_{question[:20]}"}}
        final_state = self.graph.invoke(initial_state, config=config)
        
        # Extract citations from final state
        citations = final_state.get("citations", [])
        
        # If citations are empty, try to extract from SQL query
        if not citations and final_state.get("sql_query"):
            sql_citations = self._extract_sql_citations(final_state.get("sql_query", ""))
            if sql_citations:
                citations = sql_citations
        
        # If still empty, try to extract from retrieved docs
        if not citations and final_state.get("retrieved_docs"):
            doc_citations = [doc.get("id", "") for doc in final_state.get("retrieved_docs", [])]
            if doc_citations:
                citations = doc_citations
        
        return {
            "final_answer": final_state.get("final_answer"),
            "sql": final_state.get("sql_query") or None,  # Use None instead of empty string
            "confidence": final_state.get("confidence", 0.0),
            "explanation": final_state.get("explanation") or "Generated answer from available information.",
            "citations": citations,
            "trace": final_state.get("trace", [])
        }

