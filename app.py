import streamlit as st
import os
from document_processor import DocumentProcessor
from vector_store import VectorStore
from search_engine import SearchEngine

# Page configuration
st.set_page_config(
    page_title="Document Search",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = VectorStore()
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = {}

def main():
    st.title("🔍 Smart Document Search")
    st.markdown("Upload PDF documents and search through them using AI-powered semantic search")
    
    # Sidebar for file management
    with st.sidebar:
        st.header("📁 Document Management")
        
        # File upload
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            key='file_uploader'
        )
        
        # Process uploaded files
        if uploaded_files:
            for uploaded_file in uploaded_files:
                file_id = uploaded_file.name
                if file_id not in st.session_state.uploaded_files:
                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        processor = DocumentProcessor()
                        chunks = processor.process_pdf(uploaded_file)
                        st.session_state.vector_store.add_document(
                            file_id, 
                            uploaded_file.name, 
                            chunks
                        )
                        st.session_state.uploaded_files[file_id] = uploaded_file.name
                    st.success(f"✅ {uploaded_file.name} processed!")
        
        # Display uploaded files
        st.subheader("Uploaded Documents")
        if st.session_state.uploaded_files:
            for file_id, file_name in st.session_state.uploaded_files.items():
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(f"📄 {file_name}")
                with col2:
                    if st.button("🗑️", key=f"del_{file_id}"):
                        st.session_state.vector_store.remove_document(file_id)
                        del st.session_state.uploaded_files[file_id]
                        st.rerun()
        else:
            st.info("No documents uploaded yet")
        
        st.divider()
        
        # Settings
        st.subheader("⚙️ Search Settings")
        similarity_method = st.selectbox(
            "Similarity Measure",
            ["Cosine Similarity", "Euclidean Distance"],
            key='similarity_method'
        )
        
        top_k = st.slider("Number of results", 1, 10, 5, key='top_k')
    
    # Main content area
    if not st.session_state.uploaded_files:
        st.info("👈 Please upload PDF documents using the sidebar to get started")
        st.markdown("""
        ### How it works:
        1. **Upload** one or more PDF documents
        2. **Select** which documents to search
        3. **Enter** your search query
        4. **Get** AI-powered semantic search results
        
        This app uses **Sentence Transformers** (100% free, runs locally) for embeddings!
        """)
        return
    
    # File selection for search
    st.subheader("🎯 Select Documents to Search")
    search_options = ["All Documents"] + list(st.session_state.uploaded_files.values())
    selected_files = st.multiselect(
        "Choose documents",
        options=search_options,
        default=["All Documents"],
        key='selected_files'
    )
    
    # Search query
    st.subheader("🔎 Search Query")
    query = st.text_area(
        "Enter your search query",
        placeholder="What would you like to know from your documents?",
        height=100,
        key='search_query'
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        search_button = st.button("🔍 Search", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.session_state.search_query = ""
        st.rerun()
    
    # Perform search
    if search_button and query:
        with st.spinner("Searching..."):
            # Determine which files to search
            if "All Documents" in selected_files:
                file_ids = list(st.session_state.uploaded_files.keys())
            else:
                file_ids = [fid for fid, fname in st.session_state.uploaded_files.items() 
                           if fname in selected_files]
            
            # Configure search engine
            method = 'cosine' if similarity_method == "Cosine Similarity" else 'euclidean'
            search_engine = SearchEngine(st.session_state.vector_store, method)
            
            # Get results
            results = search_engine.search(query, file_ids, top_k)
            
            # Display results
            st.subheader(f"📊 Search Results ({len(results)} found)")
            
            if not results:
                st.warning("No results found. Try a different query or upload more documents.")
            
            for i, result in enumerate(results, 1):
                with st.expander(
                    f"Result {i} - {result['filename']} (Score: {result['score']:.4f})",
                    expanded=(i <= 3)
                ):
                    st.markdown(f"**Document:** {result['filename']}")
                    st.markdown(f"**Chunk ID:** {result['chunk_id']}")
                    st.markdown(f"**Similarity Score:** {result['score']:.4f}")
                    st.markdown("---")
                    st.markdown(result['text'])

if __name__ == "__main__":
    main()