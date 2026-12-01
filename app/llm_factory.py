"""
app/llm_factory.py

Factory for instantiating LLMs based on provider configuration.
"""
from typing import Any
import logging
import functools

from app.config import settings

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _groq_pool():
    from app.llm_failover import CredentialPool
    return CredentialPool([settings.GROQ_API_KEY] + [
        getattr(settings, f"GROQ_API_KEY_{index}", "") for index in range(2, 6)
    ])

@functools.lru_cache(maxsize=4)
def get_llm(provider: str, json_mode: bool = False, temperature: float = 0.0) -> Any:
    """
    Returns a LangChain Chat model instance based on the provider.
    
    Args:
        provider: "groq" or "ollama"
        json_mode: Whether to enforce JSON output format
        temperature: Sampling temperature
    """
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        model_kwargs = {"format": "json"} if json_mode else {}
        return ChatOllama(
            model=settings.CHAT_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=temperature,
            num_thread=4,
            num_ctx=2048,
            **model_kwargs
        )
        
    elif provider == "groq":
        from langchain_groq import ChatGroq
        model_kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        max_tokens = 1024 if json_mode else None
        
        from app.llm_failover import FailoverModel
        return FailoverModel(_groq_pool(), lambda key: ChatGroq(
            model=settings.GROQ_CHAT_MODEL,
            api_key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            model_kwargs=model_kwargs,
            max_retries=0,
            timeout=60,
        ))
        
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
