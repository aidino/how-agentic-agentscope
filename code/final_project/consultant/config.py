"""Cấu hình backend và ModelFactory cho AI-Agent Consultant (vLLM / GGUF <-> DeepSeek)."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import SecretStr

from agentscope.credential import OpenAICredential
from agentscope.model import ChatModelBase, OpenAIChatModel
from shared.config import (
    DEFAULT_DEEPSEEK_MODEL,
    create_deepseek_model,
    read_env_value,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
FINAL_PROJECT_DIR: Path = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUTS_DIR: Path = FINAL_PROJECT_DIR / "outputs"

DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_LOCAL_API_KEY = "local-vllm"
DEFAULT_LOCAL_MAX_TOKENS = 4096
DEFAULT_DEEPSEEK_MAX_TOKENS = 8192
DEFAULT_MAX_TOKENS = DEFAULT_LOCAL_MAX_TOKENS
DEFAULT_TEMPERATURE = 0.2
DEFAULT_DEEPSEEK_CONTEXT_SIZE = 65536

LOCAL_PROFILES: dict[str, dict[str, Any]] = {
    "e4b": {
        "vllm_model": "google/gemma-4-E4B-it-qat-w4a16-ct",
        "gguf_repo": "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "gguf_file": "gemma-4-E4B_q4_0-it.gguf",
        "context_size": 8192,
        "cpu_offload_gb": 5,
    },
    "e2b": {
        "vllm_model": "google/gemma-4-E2B-it-qat-w4a16-ct",
        "gguf_repo": "google/gemma-4-E2B-it-qat-q4_0-gguf",
        "gguf_file": "gemma-4-E2B_q4_0-it.gguf",
        "context_size": 8192,
        "cpu_offload_gb": 2,
    },
}

_THOUGHT_START_TOKEN = "<|channel>thought"
_THOUGHT_END_TOKEN = "<channel|>"
_LINE_FENCE_OPEN_RE = re.compile(
    r"^[ \t]*(?:(`{3,})[^`\r\n]*|(~{3,})[^\r\n]*)\r?\n",
    re.MULTILINE,
)
_POS_FENCE_OPEN_RE = re.compile(
    r"[ \t]*(?:(`{3,})[^`\r\n]*|(~{3,})[^\r\n]*)\r?\n"
)
_PY_LEX_RE = re.compile(r"#|\"\"\"|'''|\"|'")

__all__ = [
    "BackendConfig",
    "DEFAULT_OUTPUTS_DIR",
    "FINAL_PROJECT_DIR",
    "LOCAL_PROFILES",
    "REPO_ROOT",
    "create_consultant_model",
    "format_local_backend_error",
    "resolve_backend_config",
    "strip_gemma_thought_channels",
    "strip_python_thought_channels",
]


@dataclass(frozen=True)
class BackendConfig:
    """Cấu hình đã chuẩn hóa cho backend suy luận của Consultant."""

    backend: Literal["vllm", "deepseek"]
    profile: Literal["e4b", "e2b"]
    model: str
    base_url: str
    api_key: str
    context_size: int
    max_tokens: int
    temperature: float
    parallel_tool_calls: bool


def _normalize_backend(raw_backend: str) -> Literal["vllm", "deepseek"]:
    normalized = raw_backend.strip().lower()
    if normalized in {"vllm", "local"}:
        return "vllm"
    if normalized == "deepseek":
        return "deepseek"
    raise ValueError(
        f"Unsupported backend {raw_backend!r}. Expected 'vllm' (or 'local') or 'deepseek'."
    )


def _normalize_profile(raw_profile: str) -> Literal["e4b", "e2b"]:
    normalized = raw_profile.strip().lower()
    if normalized == "e4b":
        return "e4b"
    if normalized == "e2b":
        return "e2b"
    raise ValueError(
        f"Unsupported profile {raw_profile!r}. Expected one of: {', '.join(LOCAL_PROFILES)}."
    )


def _parse_positive_int(value: int | str, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be > 0, got {parsed}.")
    return parsed


def _validate_temperature(value: float) -> float:
    temp = float(value)
    if temp < 0.0 or temp > 2.0:
        raise ValueError(f"temperature must be between 0.0 and 2.0, got {temp}.")
    return temp


def _validate_model_override(model: str) -> str:
    stripped = model.strip()
    if not stripped:
        raise ValueError("model must be a non-empty string.")
    return stripped


def resolve_backend_config(
    *,
    backend: str | None = None,
    profile: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    context_size: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    env_path: Path | None = None,
) -> BackendConfig:
    """Phân giải cấu hình backend từ tham số gọi, biến môi trường và `.env`."""
    raw_backend = (
        backend
        or read_env_value("CONSULTANT_BACKEND", env_path=env_path)
        or "vllm"
    )
    resolved_backend = _normalize_backend(raw_backend)

    raw_profile = (
        profile
        or read_env_value("VLLM_PROFILE", env_path=env_path)
        or "e4b"
    )
    resolved_profile = _normalize_profile(raw_profile)
    profile_spec = LOCAL_PROFILES[resolved_profile]

    default_max_tokens = (
        DEFAULT_DEEPSEEK_MAX_TOKENS
        if resolved_backend == "deepseek"
        else DEFAULT_LOCAL_MAX_TOKENS
    )
    resolved_max_tokens = _parse_positive_int(
        default_max_tokens if max_tokens is None else max_tokens,
        "max_tokens",
    )
    resolved_temperature = _validate_temperature(
        DEFAULT_TEMPERATURE if temperature is None else temperature
    )

    if resolved_backend == "vllm":
        if context_size is not None:
            resolved_context_size = _parse_positive_int(context_size, "context_size")
        else:
            env_ctx = read_env_value("LOCAL_LLM_CONTEXT_SIZE", env_path=env_path) or read_env_value(
                "VLLM_CONTEXT_SIZE", env_path=env_path
            )
            resolved_context_size = (
                _parse_positive_int(env_ctx, "context_size")
                if env_ctx
                else int(profile_spec["context_size"])
            )

        if model is not None:
            resolved_model = _validate_model_override(model)
        elif profile is not None:
            # Explicit profile selection switches to that profile's model unless model is also specified.
            resolved_model = str(profile_spec["vllm_model"])
        else:
            resolved_model = (
                read_env_value("LOCAL_LLM_MODEL", env_path=env_path)
                or read_env_value("VLLM_MODEL", env_path=env_path)
                or str(profile_spec["vllm_model"])
            )

        resolved_base_url = (
            base_url
            or read_env_value("LOCAL_LLM_BASE_URL", env_path=env_path)
            or read_env_value("VLLM_BASE_URL", env_path=env_path)
            or DEFAULT_LOCAL_BASE_URL
        ).rstrip("/")

        resolved_api_key = (
            read_env_value("LOCAL_LLM_API_KEY", env_path=env_path)
            or read_env_value("VLLM_API_KEY", env_path=env_path)
            or DEFAULT_LOCAL_API_KEY
        )
        parallel_tool_calls = False
    else:
        resolved_context_size = _parse_positive_int(
            DEFAULT_DEEPSEEK_CONTEXT_SIZE if context_size is None else context_size,
            "context_size",
        )
        if model is not None:
            resolved_model = _validate_model_override(model)
        else:
            resolved_model = (
                read_env_value("DEEPSEEK_MODEL", env_path=env_path)
                or DEFAULT_DEEPSEEK_MODEL
            )
        resolved_base_url = (base_url or "https://api.deepseek.com").rstrip("/")
        resolved_api_key = read_env_value(
            "DEEPSEEK_API_KEY",
            env_path=env_path,
            reject_value="your_deepseek_api_key_here",
        )
        parallel_tool_calls = True

    return BackendConfig(
        backend=resolved_backend,
        profile=resolved_profile,
        model=resolved_model,
        base_url=resolved_base_url,
        api_key=resolved_api_key,
        context_size=resolved_context_size,
        max_tokens=resolved_max_tokens,
        temperature=resolved_temperature,
        parallel_tool_calls=parallel_tool_calls,
    )


def create_consultant_model(
    config: BackendConfig | None = None,
    *,
    backend: str | None = None,
    profile: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    env_path: Path | None = None,
) -> ChatModelBase:
    """Khởi tạo trực tiếp ChatModel chuẩn của AgentScope 2.0.13 theo backend đã chọn."""
    if config is None:
        cfg = resolve_backend_config(
            backend=backend,
            profile=profile,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            env_path=env_path,
        )
    else:
        if backend is not None or profile is not None:
            same_backend = (
                backend is None or _normalize_backend(backend) == config.backend
            )
            cfg = resolve_backend_config(
                backend=backend or config.backend,
                profile=profile or config.profile,
                model=(
                    model
                    if model is not None
                    else (config.model if (same_backend and profile is None) else None)
                ),
                base_url=config.base_url if same_backend else None,
                context_size=config.context_size if same_backend else None,
                max_tokens=(
                    max_tokens
                    if max_tokens is not None
                    else (config.max_tokens if same_backend else None)
                ),
                temperature=config.temperature if temperature is None else temperature,
                env_path=env_path,
            )
        else:
            cfg = replace(
                config,
                model=_validate_model_override(model) if model is not None else config.model,
                max_tokens=_parse_positive_int(
                    config.max_tokens if max_tokens is None else max_tokens,
                    "max_tokens",
                ),
                temperature=_validate_temperature(
                    config.temperature if temperature is None else temperature
                ),
            )

    if cfg.backend == "vllm":
        credential = OpenAICredential(
            api_key=SecretStr(cfg.api_key),
            base_url=cfg.base_url,
        )
        parameters = OpenAIChatModel.Parameters(
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            parallel_tool_calls=cfg.parallel_tool_calls,
        )
        return OpenAIChatModel(
            credential=credential,
            model=cfg.model,
            parameters=parameters,
            context_size=cfg.context_size,
        )

    return create_deepseek_model(
        model=cfg.model,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        env_path=env_path,
    )


def strip_gemma_thought_channels(text: str) -> str:
    """Loại bỏ `<|channel>thought...<channel|>` trong output LLM/Markdown ngoài fenced code blocks.

    Hàm này dành cho văn bản Markdown/LLM trước khi trích xuất block code (ví dụ `BLUEPRINT.md`).
    Các fenced code blocks (```` ``` ```` và `~~~`, gồm cả block rỗng và CRLF) được giữ nguyên văn.
    Nếu cần làm sạch mã nguồn Python thô nằm ngoài Markdown fence, hãy dùng
    `strip_python_thought_channels` để tránh cắt nhầm bên trong chuỗi literal Python.
    """
    if not text or _THOUGHT_START_TOKEN not in text:
        return text

    chunks: list[str] = []
    pos = 0
    length = len(text)
    just_stripped_thought = False
    stripped_leading_thought = False

    while pos < length:
        thought_idx = text.find(_THOUGHT_START_TOKEN, pos)
        fence_match = (
            _POS_FENCE_OPEN_RE.match(text, pos) if just_stripped_thought else None
        )
        if fence_match is None:
            fence_match = _LINE_FENCE_OPEN_RE.search(text, pos)
        fence_idx = fence_match.start() if fence_match else -1

        if thought_idx == -1 and fence_idx == -1:
            chunks.append(text[pos:])
            break

        # Process whichever token appears earlier in the stream.
        if thought_idx != -1 and (fence_idx == -1 or thought_idx < fence_idx):
            if pos == 0 and thought_idx == 0:
                stripped_leading_thought = True
            chunks.append(text[pos:thought_idx])
            end_idx = text.find(
                _THOUGHT_END_TOKEN, thought_idx + len(_THOUGHT_START_TOKEN)
            )
            if end_idx == -1:
                # Unclosed marker: preserve remaining text rather than silently truncating.
                chunks.append(text[thought_idx:])
                break
            pos = end_idx + len(_THOUGHT_END_TOKEN)
            just_stripped_thought = True
        else:
            assert fence_match is not None
            just_stripped_thought = False
            chunks.append(text[pos:fence_idx])
            marker = fence_match.group(1) or fence_match.group(2)
            fence_char = marker[0]
            fence_len = len(marker)
            close_re = re.compile(
                rf"\r?\n[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*(?=\r?\n|$)"
            )
            close_match = close_re.search(text, fence_match.end() - 1)
            if close_match is None:
                chunks.append(text[fence_idx:])
                break
            block_end = close_match.end()
            chunks.append(text[fence_idx:block_end])
            pos = block_end

    result = "".join(chunks)
    if stripped_leading_thought:
        result = result.lstrip("\r\n")
    return result


def strip_python_thought_channels(source: str) -> str:
    """Loại bỏ `<|channel>thought...<channel|>` trong mã nguồn Python thô ngoài string/comment."""
    if not source or _THOUGHT_START_TOKEN not in source:
        return source

    chunks: list[str] = []
    pos = 0
    length = len(source)
    stripped_leading_thought = False

    while pos < length:
        thought_idx = source.find(_THOUGHT_START_TOKEN, pos)
        if thought_idx == -1:
            chunks.append(source[pos:])
            break

        lex_match = _PY_LEX_RE.search(source, pos, thought_idx)
        if lex_match is None:
            if pos == 0 and thought_idx == 0:
                stripped_leading_thought = True
            chunks.append(source[pos:thought_idx])
            end_idx = source.find(
                _THOUGHT_END_TOKEN, thought_idx + len(_THOUGHT_START_TOKEN)
            )
            if end_idx == -1:
                chunks.append(source[thought_idx:])
                break
            pos = end_idx + len(_THOUGHT_END_TOKEN)
            continue

        token = lex_match.group(0)
        token_start = lex_match.start()
        chunks.append(source[pos:token_start])

        if token == "#":
            newline_idx = source.find("\n", token_start)
            if newline_idx == -1:
                chunks.append(source[token_start:])
                break
            chunks.append(source[token_start : newline_idx + 1])
            pos = newline_idx + 1
            continue

        quote = token
        quote_len = len(quote)
        scan = token_start + quote_len
        while scan < length:
            ch = source[scan]
            if ch == "\\":
                scan += 2
                continue
            if source.startswith(quote, scan):
                scan += quote_len
                break
            scan += 1
        chunks.append(source[token_start:scan])
        pos = scan

    result = "".join(chunks)
    if stripped_leading_thought:
        result = result.lstrip("\r\n")
    return result


def format_local_backend_error(exc: Exception, config: BackendConfig) -> str:
    """Tạo thông báo lỗi rõ ràng kèm lệnh khởi động server local hoặc chuyển DeepSeek."""
    script_dir = "code/final_project/scripts"
    return (
        f"Không thể kết nối tới local OpenAI-compatible LLM tại {config.base_url} "
        f"(model={config.model}, profile={config.profile}): {type(exc).__name__}: {exc}\n"
        "Hãy chọn một trong các cách sau:\n"
        f"  1. Khởi chạy vLLM local:  bash {script_dir}/serve_vllm.sh {config.profile}\n"
        f"  2. Hoặc dùng dự phòng GGUF: bash {script_dir}/serve_llama_gguf.sh {config.profile}\n"
        "  3. Hoặc chuyển sang DeepSeek Cloud: thêm cờ --backend deepseek "
        "(hoặc đặt CONSULTANT_BACKEND=deepseek trong .env)."
    )
