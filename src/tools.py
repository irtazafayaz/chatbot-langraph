from langchain_core.tools import tool
from src.logger import logger

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    logger.info(f"calculator called | expression={expression!r}")
    try:
        result = eval(expression, {"__builtins__": None}, {})
        logger.info(f"calculator result={result}")
        return str(result)
    except Exception as e:
        logger.warning(f"calculator failed | expression={expression!r} | error={e}")
        return f"Error: {str(e)}"
