"""
RAG retriever using TF-IDF for document chunking and search.
"""
import os
import re
from typing import List, Dict, Any, Tuple
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class DocumentChunk:
    """Represents a chunk of a document."""
    
    def __init__(self, chunk_id: str, content: str, source: str, score: float = 0.0):
        self.chunk_id = chunk_id
        self.content = content
        self.source = source
        self.score = score
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'id': self.chunk_id,
            'content': self.content,
            'source': self.source,
            'score': self.score
        }


class TFIDFRetriever:
    """TF-IDF based retriever for document chunks."""
    
    def __init__(self, docs_dir: str = "docs"):
        """
        Initialize retriever.
        
        Args:
            docs_dir: Directory containing markdown documents
        """
        self.docs_dir = Path(docs_dir)
        self.chunks: List[DocumentChunk] = []
        self.vectorizer = None
        self.chunk_vectors = None
        self._load_and_chunk_documents()
        self._build_index()
    
    def _load_and_chunk_documents(self):
        """Load documents and split into small chunks."""
        if not self.docs_dir.exists():
            raise ValueError(f"Docs directory not found: {self.docs_dir}")
        
        chunk_counter = 0
        
        # Process each markdown file
        for md_file in self.docs_dir.glob("*.md"):
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split into paragraphs (chunks)
            # Split by double newlines or by markdown headers
            paragraphs = re.split(r'\n\n+|\n(?=#)', content)
            
            for para in paragraphs:
                para = para.strip()
                if len(para) < 10:  # Skip very short chunks
                    continue
                
                # Create chunk ID: filename::chunkN
                filename = md_file.stem
                chunk_id = f"{filename}::chunk{chunk_counter}"
                
                chunk = DocumentChunk(
                    chunk_id=chunk_id,
                    content=para,
                    source=filename
                )
                self.chunks.append(chunk)
                chunk_counter += 1
    
    def _build_index(self):
        """Build TF-IDF index."""
        if not self.chunks:
            return
        
        # Extract text content
        texts = [chunk.content for chunk in self.chunks]
        
        # Create TF-IDF vectors
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95
        )
        
        self.chunk_vectors = self.vectorizer.fit_transform(texts)
    
    def retrieve(self, query: str, top_k: int = 5) -> List[DocumentChunk]:
        """
        Retrieve top-k most relevant chunks.
        
        Args:
            query: Search query
            top_k: Number of chunks to return
            
        Returns:
            List of DocumentChunk objects with scores
        """
        if not self.chunks or self.vectorizer is None:
            return []
        
        # Vectorize query
        query_vector = self.vectorizer.transform([query])
        
        # Compute cosine similarity
        similarities = cosine_similarity(query_vector, self.chunk_vectors)[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Create results with scores
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            chunk.score = float(similarities[idx])
            results.append(chunk)
        
        return results
    
    def get_all_chunks(self) -> List[DocumentChunk]:
        """Get all chunks (for debugging)."""
        return self.chunks

