import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from src.logger import logger

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def load_and_split(upload_file) -> list:
    """Load and split a document into chunks."""
    logger.info(f"Loading and splitting document: {upload_file.name}")
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(upload_file.read())
        tmp_file_path = tmp_file.name

    try:
        if upload_file.name.endswith(".pdf"):
            loader = PyPDFLoader(tmp_file_path)
        elif upload_file.name.endswith(".txt"):
            loader = TextLoader(tmp_file_path)
        else:
            raise ValueError("Unsupported file type. Only PDF and TXT are supported.")

        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Document split into {len(chunks)} chunks.")
        return chunks
    finally:
        os.remove(tmp_file_path)
        
def build_vectorstore(chunks: list, thread_id: str) -> Chroma:
    """Build and persist a vector store from document chunks, scoped to a thread."""
    persist_dir = f"./chroma_db/{thread_id}"
    logger.info(f"Building vector store for thread={thread_id}")
    vector_store = Chroma.from_documents(chunks, embeddings, persist_directory=persist_dir)
    logger.info("Vector store built successfully.")
    return vector_store

def load_vectorstore(thread_id: str) -> Chroma:
    persist_dir = f"./chroma_db/{thread_id}"
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)


_active_thread_id = {"value": None}


def set_active_thread(thread_id: str):
    _active_thread_id["value"] = thread_id


@tool
def search_document(query: str) -> str:
    """Search the uploaded document for information relevant to the query. Use this when the user asks about the content of a document they uploaded."""
    thread_id = _active_thread_id["value"]
    if not thread_id:
        return "No document has been uploaded yet."
    try:
        vectorstore = load_vectorstore(thread_id)
        results = vectorstore.similarity_search(query, k=4)
        if not results:
            return "No relevant content found in the uploaded document."
        return "\n\n---\n\n".join(doc.page_content for doc in results)
    except Exception as e:
        logger.warning(f"search_document failed: {e}")
        return f"Error searching document: {e}"