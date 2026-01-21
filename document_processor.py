import PyPDF2
from io import BytesIO
import re

class DocumentProcessor:
    """Handles PDF processing and text chunking"""
    
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        """
        Initialize document processor
        
        Args:
            chunk_size: Target size for each chunk (in characters)
            chunk_overlap: Overlap between chunks to maintain context
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def process_pdf(self, pdf_file):
        """
        Extract text from PDF and create chunks
        
        Args:
            pdf_file: Uploaded PDF file object
            
        Returns:
            List of text chunks
        """
        # Extract text from PDF
        text = self._extract_text_from_pdf(pdf_file)
        
        # Clean the text
        text = self._clean_text(text)
        
        # Create chunks
        chunks = self._create_chunks(text)
        
        return chunks
    
    def _extract_text_from_pdf(self, pdf_file):
        """Extract text from PDF file"""
        pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_file.read()))
        text = ""
        
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        
        return text
    
    def _clean_text(self, text):
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r"[^\w\s.,!?;:\-()\[\]{}\"']", "", text)

        
        return text.strip()
    
    def _create_chunks(self, text):
        """
        Create overlapping chunks from text
        
        Strategy: Split by sentences/paragraphs while maintaining context
        """
        chunks = []
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        current_chunk = ""
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence exceeds chunk size and we have content
            if current_size + sentence_size > self.chunk_size and current_chunk:
                chunks.append(current_chunk.strip())
                
                # Start new chunk with overlap from previous chunk
                overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                current_chunk = overlap_text + " " + sentence
                current_size = len(current_chunk)
            else:
                current_chunk += " " + sentence
                current_size += sentence_size
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks