import tempfile
import os
import shutil
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.tools import tool
from src.logger import logger
from src.model_providers import get_embeddings

embeddings = get_embeddings()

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
        
_vectorstore_cache: dict[str, Chroma] = {}


def build_vectorstore(chunks: list, thread_id: str) -> Chroma:
    """Build and persist a vector store from document chunks, scoped to a thread."""
    persist_dir = f"./chroma_db/{thread_id}"
    logger.info(f"Building vector store for thread={thread_id}")
    vector_store = Chroma.from_documents(chunks, embeddings, persist_directory=persist_dir)
    _vectorstore_cache[thread_id] = vector_store
    logger.info("Vector store built successfully.")
    return vector_store

def load_vectorstore(thread_id: str) -> Chroma:
    if thread_id not in _vectorstore_cache:
        persist_dir = f"./chroma_db/{thread_id}"
        _vectorstore_cache[thread_id] = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return _vectorstore_cache[thread_id]

def delete_vectorstore(thread_id: str) -> None:
    """Drop a thread's cached vector store and remove its on-disk persistence directory."""
    _vectorstore_cache.pop(thread_id, None)
    persist_dir = f"./chroma_db/{thread_id}"
    if os.path.isdir(persist_dir):
        shutil.rmtree(persist_dir, ignore_errors=True)
        logger.info(f"Removed vector store directory for thread={thread_id}")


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