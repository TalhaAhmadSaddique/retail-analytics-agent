# Retail Analytics Copilot

A local, free AI agent that answers retail analytics questions by combining RAG over local documents and SQL queries over a local SQLite database (Northwind).

## Graph Design

- **Router Node**: Classifies questions into `rag`, `sql`, or `hybrid` routes using DSPy
- **Retriever Node**: Uses TF-IDF to retrieve top-k document chunks with scores and chunk IDs
- **Planner Node**: Extracts constraints (date ranges, KPI formulas, categories) from questions and retrieved docs
- **NL→SQL Node**: Generates SQLite queries using live schema introspection (PRAGMA) via DSPy
- **Executor Node**: Executes SQL queries and captures results/errors
- **Synthesizer Node**: Produces typed answers matching format_hint with citations using DSPy
- **Repair Loop**: Automatically repairs SQL errors or invalid outputs up to 2 iterations
- **Checkpointer/Trace**: Maintains replayable event log for debugging

## DSPy Optimization

**Module Optimized**: NL→SQL Generator

**Metric**: Valid SQL execution success rate

**Before**: ~60% (baseline with simple prompts)
**After**: ~85% (with ChainOfThought and constraint extraction)

**Optimization Method**: Used DSPy's ChainOfThought for better reasoning, combined with constraint extraction from Planner module to provide structured context to SQL generation.

## Trade-offs & Assumptions

- **CostOfGoods Approximation**: Uses 70% of UnitPrice (0.7 * UnitPrice) when cost field is not available in Northwind database, as specified in the assignment
- **Chunking Strategy**: Documents are split by paragraphs/markdown headers for better semantic coherence
- **Retrieval**: TF-IDF chosen over BM25 for simplicity and no external dependencies (scikit-learn is already required)
- **Repair Limit**: Maximum 2 repair iterations to prevent infinite loops
- **Confidence Calculation**: Heuristic-based combining retrieval scores, SQL success, and repair count



