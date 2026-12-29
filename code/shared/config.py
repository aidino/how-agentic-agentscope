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
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


__all__ = [
    "DEFAULT_DEEPSEEK_MODEL",
    "create_deepseek_model",
    "has_deepseek_api_key",
    "load_deepseek_credential",
    "read_env_value",
]


def read_env_value(
    key: str,
    env_path: Path | None = None,
    *,
    reject_value: str | None = None,
) -> str:
    """Đọc giá trị cấu hình từ biến môi trường và/hoặc file `.env` mà không mutate `os.environ`.

    Thứ tự ưu tiên khi `env_path is None`: `os.environ` > `<repo>/.env` > `""`.
    Khi truyền tường minh `env_path`: file `env_path` > `os.environ` > `""`.
    """

    def _clean(val: object) -> str:
        text = str(val or "").strip()
        return "" if (reject_value is not None and text == reject_value) else text

    if env_path is not None:
        file_values = dotenv_values(env_path) if env_path.is_file() else {}
        from_file = _clean(file_values.get(key))
        if from_file:
            return from_file
        return _clean(os.environ.get(key))

    from_env = _clean(os.environ.get(key))
    if from_env:
        return from_env

    default_env = _REPO_ROOT / ".env"
    file_values = dotenv_values(default_env) if default_env.is_file() else {}
    return _clean(file_values.get(key))


def _read_api_key(env_path: Path | None = None) -> str:
    """Đọc DEEPSEEK_API_KEY mà không làm rò rỉ giá trị."""
    return read_env_value(
        "DEEPSEEK_API_KEY",
        env_path=env_path,
        reject_value=_PLACEHOLDER_KEY,
    )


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
    model: str | None = None,
    *,
    temperature: float | None = None,
    thinking_enable: bool | None = None,
    max_tokens: int | None = None,
    env_path: Path | None = None,
) -> DeepSeekChatModel:
    """Khởi tạo DeepSeekChatModel của AgentScope 2.0.13 với các tham số tùy chọn.

    Khi không truyền `model`, ưu tiên `DEEPSEEK_MODEL` từ `os.environ` > `.env` > `"deepseek-chat"`.
    """
    credential = load_deepseek_credential(env_path=env_path)
    resolved_model = (
        model
        or read_env_value("DEEPSEEK_MODEL", env_path=env_path)
        or DEFAULT_DEEPSEEK_MODEL
    )
    parameters: DeepSeekChatModel.Parameters | None = None
    if any(v is not None for v in (temperature, thinking_enable, max_tokens)):
        parameters = DeepSeekChatModel.Parameters(
            temperature=temperature,
            thinking_enable=thinking_enable,
            max_tokens=max_tokens,
        )
    return DeepSeekChatModel(
        credential=credential,
        model=resolved_model,
        parameters=parameters,
    )
