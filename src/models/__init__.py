from src.models.base_model import BaseModel, Reply
from src.models.claude_model import ClaudeModel
from src.models.gemini_model import GeminiModel
from src.models.qwen_model import QwenModel
from src.models.smolvlm_model import SmolVLMModel

MODELS: dict[str, type[BaseModel]] = {
    "claude": ClaudeModel, "gemini": GeminiModel, "qwen": QwenModel, "smolvlm": SmolVLMModel,
}


def get_model(name: str) -> type[BaseModel]:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; available: {list(MODELS)}")
    return MODELS[name]


__all__ = ["BaseModel", "Reply", "ClaudeModel", "GeminiModel", "QwenModel", "SmolVLMModel", "MODELS", "get_model"]
