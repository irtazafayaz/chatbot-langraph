import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_cerebras import ChatCerebras
from langchain_huggingface import HuggingFaceEmbeddings
from src.logger import logger

load_dotenv()

_embeddings_cache: dict[str, HuggingFaceEmbeddings] = {}

def get_llm(tools=None, model=None, cerebras_model=None, temperature=None, max_tokens=None):

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is not set in the env.")

    model = model or os.getenv("GROQ_API_MODEL")
    temperature = temperature if temperature is not None else os.getenv("GROQ_API_TEMPERATURE", 0.7)
    max_tokens = max_tokens or int(os.getenv("GROQ_API_MAX_TOKENS", 512))

    primary_model = ChatGroq(model=model, groq_api_key=groq_api_key, temperature=temperature, max_tokens=max_tokens)

    if tools:
        primary_model = primary_model.bind_tools(tools)

    cerebras_api_key = os.getenv("CEREBRAS_API_KEY")
    if not cerebras_api_key:
        logger.warning("CEREBRAS_API_KEY not set - running without a fallback model.")
        return primary_model

    cerebras_model = cerebras_model or os.getenv("CEREBRAS_MODEL", "llama-3.3-70b")
    fallback_model = ChatCerebras(model=cerebras_model, api_key=cerebras_api_key, temperature=temperature, max_tokens=max_tokens)

    if tools:
        fallback_model = fallback_model.bind_tools(tools)

    return primary_model.with_fallbacks([fallback_model])

def get_embeddings(model=None) -> HuggingFaceEmbeddings:
    model = model or os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    if model not in _embeddings_cache:
        _embeddings_cache[model] = HuggingFaceEmbeddings(model_name=model)
        
    return _embeddings_cache[model]