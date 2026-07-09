import os
from dotenv import load_dotenv
from dataclasses import dataclass

@dataclass
class ChatbotConfig:
    groq_api_key: str
    github_token: str
    cerebras_api_key: str
    model: str = "llama-3.3-70b-versatile"
    cerebras_model: str = "llama-3.3-70b"
    temperature: float = 0.7
    max_tokens: int = 512
    context_window_tokens: int = 4000

    def __post_init__(self):
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set in the environment variables.")
        if not self.github_token:
            raise ValueError("GITHUB_PERSONAL_ACCESS_TOKEN is not set in the environment variables.")
        # cerebras_api_key is optional: when unset, the Cerebras fallback is simply skipped.

def load_config() -> ChatbotConfig:
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    github_token = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
    cerebras_api_key = os.getenv("CEREBRAS_API_KEY")
    return ChatbotConfig(
        groq_api_key=groq_api_key,
        github_token=github_token,
        cerebras_api_key=cerebras_api_key,
        model=os.getenv("GROQ_API_MODEL", "llama-3.3-70b-versatile"),
        cerebras_model=os.getenv("CEREBRAS_MODEL", "llama-3.3-70b"),
        temperature=float(os.getenv("GROQ_API_TEMPERATURE", 0.7)),
        max_tokens=int(os.getenv("GROQ_API_MAX_TOKENS", 512)),
        context_window_tokens=int(os.getenv("CONTEXT_WINDOW_TOKENS", 4000)),
    )