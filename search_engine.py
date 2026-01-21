import numpy as np
from scipy.spatial.distance import cosine, euclidean
from sentence_transformers import SentenceTransformer

class SearchEngine:
    """Handles semantic search over document chunks"""
    
    def __init__(self, vector_store, similarity_method='cosine'):
        """
        Initialize search engine
        
        Args:
            vector_store: VectorStore instance
            similarity_method: 'cosine' or 'euclidean'
        """
        self.vector_store = vector_store
        self.similarity_method = similarity_method
        self.model = vector_store.model  # Reuse the same model
    
    def search(self, query, file_ids=None, top_k=5):
        """
        Search for relevant chunks
        
        Args:
            query: Search query text
            file_ids: List of file IDs to search in (None for all)
            top_k: Number of results to return
            
        Returns:
            List of dictionaries with search results
        """
        # Generate query embedding
        query_embedding = self._generate_query_embedding(query)
        
        # Get all chunks from specified documents
        chunks = self.vector_store.get_all_chunks(file_ids)
        
        if not chunks:
            return []
        
        # Calculate similarities
        results = []
        for file_id, filename, chunk_idx, chunk_text, chunk_embedding in chunks:
            similarity = self._calculate_similarity(query_embedding, chunk_embedding)
            
            results.append({
                'file_id': file_id,
                'filename': filename,
                'chunk_id': chunk_idx,
                'text': chunk_text,
                'score': similarity
            })
        
        # Sort by similarity (higher is better for cosine, lower is better for euclidean)
        if self.similarity_method == 'cosine':
            results.sort(key=lambda x: x['score'], reverse=True)
        else:
            results.sort(key=lambda x: x['score'])
        
        return results[:top_k]
    
    def _generate_query_embedding(self, query):
        """Generate embedding for search query"""
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        return embedding
    
    def _calculate_similarity(self, query_embedding, chunk_embedding):
        """
        Calculate similarity between query and chunk
        
        Returns:
            Similarity score (higher is more similar for cosine, lower for euclidean)
        """
        if self.similarity_method == 'cosine':
            # Cosine similarity (1 - cosine distance)
            # Since embeddings are normalized, we can use dot product
            return np.dot(query_embedding, chunk_embedding)
        else:
            # Euclidean distance (lower is more similar)
            return euclidean(query_embedding, chunk_embedding)