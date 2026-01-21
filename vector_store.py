import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer

class VectorStore:
    """Manages document vectors and metadata using local embeddings"""
    
    def __init__(self, storage_path='vector_store.pkl', model_name='all-MiniLM-L6-v2'):
        """
        Initialize vector store
        
        Args:
            storage_path: Path to save/load vector store
            model_name: Sentence transformer model to use
                       'all-MiniLM-L6-v2' - Fast, lightweight (80MB)
                       'all-mpnet-base-v2' - Better quality (420MB)
        """
        self.storage_path = storage_path
        self.documents = {}  # {file_id: {filename, chunks, embeddings}}
        
        # Load the embedding model (runs locally, no API needed!)
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("Model loaded successfully!")
        
        self.load()
    
    def add_document(self, file_id, filename, chunks):
        """
        Add a document with its chunks to the store
        
        Args:
            file_id: Unique identifier for the document
            filename: Original filename
            chunks: List of text chunks
        """
        # Generate embeddings for all chunks
        embeddings = self._generate_embeddings(chunks)
        
        self.documents[file_id] = {
            'filename': filename,
            'chunks': chunks,
            'embeddings': embeddings
        }
        
        self.save()
    
    def remove_document(self, file_id):
        """Remove a document from the store"""
        if file_id in self.documents:
            del self.documents[file_id]
            self.save()
    
    def get_document_chunks(self, file_id):
        """Get all chunks for a specific document"""
        if file_id in self.documents:
            return self.documents[file_id]['chunks']
        return []
    
    def get_all_chunks(self, file_ids=None):
        """
        Get chunks from specified documents
        
        Args:
            file_ids: List of file IDs to get chunks from. If None, get all.
            
        Returns:
            List of (file_id, filename, chunk_idx, chunk_text, embedding)
        """
        result = []
        
        if file_ids is None:
            file_ids = list(self.documents.keys())
        
        for file_id in file_ids:
            if file_id in self.documents:
                doc = self.documents[file_id]
                for idx, (chunk, embedding) in enumerate(zip(doc['chunks'], doc['embeddings'])):
                    result.append((file_id, doc['filename'], idx, chunk, embedding))
        
        return result
    
    def _generate_embeddings(self, texts):
        """
        Generate embeddings using Sentence Transformers (local, free!)
        
        Args:
            texts: List of text strings
            
        Returns:
            numpy array of embeddings
        """
        # Encode all texts at once (much faster than one-by-one)
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalize for better cosine similarity
        )
        
        return embeddings
    
    def save(self):
        """Save vector store to disk"""
        # Don't save the model, only the documents
        save_data = {
            'documents': self.documents
        }
        with open(self.storage_path, 'wb') as f:
            pickle.dump(save_data, f)
    
    def load(self):
        """Load vector store from disk"""
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, 'rb') as f:
                    save_data = pickle.load(f)
                    self.documents = save_data.get('documents', {})
                print(f"Loaded {len(self.documents)} documents from storage")
            except Exception as e:
                print(f"Error loading vector store: {e}")
                self.documents = {}