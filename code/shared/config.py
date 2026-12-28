"""Nạp cấu hình và khởi tạo DeepSeekChatModel cho AgentScope 2.0.13."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

from agentscope.credential import DeepSeekCredential
from agentscope.model import DeepSeekChatModel

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLACEHOLDER_KEY = "your_deepseek_api_key_here"


def _read_api_key(env_path: Path | None = None) -> str:
    """Đọc DEEPSEEK_API_KEY từ file .env và/hoặc biến môi trường mà không làm rò rỉ giá trị."""
    if env_path is not None:
        file_values = dotenv_values(env_path) if env_path.is_file() else {}
        raw = str(file_values.get("DEEPSEEK_API_KEY") or "").strip()
        if raw and raw != _PLACEHOLDER_KEY:
            return raw
        env_val = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        return "" if env_val == _PLACEHOLDER_KEY else env_val

    env_val = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_val and env_val != _PLACEHOLDER_KEY:
        return env_val

    default_env = _REPO_ROOT / ".env"
    file_values = dotenv_values(default_env) if default_env.is_file() else {}
    raw = str(file_values.get("DEEPSEEK_API_KEY") or "").strip()
    return "" if raw == _PLACEHOLDER_KEY else raw


def has_deepseek_api_key(env_path: Path | None = None) -> bool:
    """Kiểm tra có sẵn DEEPSEEK_API_KEY hợp lệ (không rỗng, không phải placeholder)."""
    return bool(_read_api_key(env_path=env_path))


def load_deepseek_credential(env_path: Path | None = None) -> DeepSeekCredential:
    """Tạo DeepSeekCredential từ .env gốc repo hoặc đường dẫn chỉ định.

    Raises:
        RuntimeError: Khi thiếu DEEPSEEK_API_KEY hoặc vẫn đang để giá trị mẫu.
    """
    api_key = _read_api_key(env_path=env_path)
    if not api_key:
        target = env_path if env_path is not None else _REPO_ROOT / ".env"
        raise RuntimeError(
            "Thiếu biến DEEPSEEK_API_KEY. Hãy sao chép `.env.example` thành `.env` "
            f"(đang tìm tại: {target}) và điền khóa API DeepSeek hợp lệ, "
            "hoặc export biến môi trường DEEPSEEK_API_KEY trước khi chạy."
        )
    return DeepSeekCredential(api_key=SecretStr(api_key))


def create_deepseek_model(
    model: str = "deepseek-chat",
    *,
    temperature: float | None = None,
    thinking_enable: bool | None = None,
    max_tokens: int | None = None,
    env_path: Path | None = None,
) -> DeepSeekChatModel:
    """Khởi tạo DeepSeekChatModel của AgentScope 2.0.13 với các tham số tùy chọn."""
    credential = load_deepseek_credential(env_path=env_path)
    parameters: DeepSeekChatModel.Parameters | None = None
    if any(v is not None for v in (temperature, thinking_enable, max_tokens)):
        parameters = DeepSeekChatModel.Parameters(
            temperature=temperature,
            thinking_enable=thinking_enable,
            max_tokens=max_tokens,
        )
    return DeepSeekChatModel(
        credential=credential,
        model=model,
        parameters=parameters,
    )
