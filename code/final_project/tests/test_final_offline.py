from __future__ import annotations

import os
from pathlib import Path

import pytest
from agentscope.model import DeepSeekChatModel, OpenAIChatModel

from final_project.consultant.config import (
    LOCAL_PROFILES,
    create_consultant_model,
    format_local_backend_error,
    resolve_backend_config,
    strip_gemma_thought_channels,
)


def test_resolve_backend_defaults_to_vllm_e4b_and_supports_e2b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CONSULTANT_BACKEND", raising=False)
    monkeypatch.delenv("VLLM_PROFILE", raising=False)
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    monkeypatch.delenv("VLLM_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_CONTEXT_SIZE", raising=False)

    cfg = resolve_backend_config(env_path=tmp_path / "empty.env")
    assert cfg.backend == "vllm"
    assert cfg.profile == "e4b"
    assert cfg.model == LOCAL_PROFILES["e4b"]["vllm_model"]
    assert cfg.base_url == "http://127.0.0.1:8000/v1"
    assert cfg.context_size == 8192
    assert cfg.parallel_tool_calls is False

    cfg_e2b = resolve_backend_config(profile="e2b", env_path=tmp_path / "empty.env")
    assert cfg_e2b.model == LOCAL_PROFILES["e2b"]["vllm_model"]


def test_model_factory_switches_vllm_and_deepseek(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-test-fake-key\n", encoding="utf-8")

    local_model = create_consultant_model(
        backend="vllm", profile="e4b", max_tokens=1200, env_path=env_file
    )
    assert isinstance(local_model, OpenAIChatModel)
    assert local_model.parameters is not None
    assert local_model.parameters.parallel_tool_calls is False
    assert local_model.parameters.max_tokens == 1200

    cloud_model = create_consultant_model(
        backend="deepseek", max_tokens=1500, env_path=env_file
    )
    assert isinstance(cloud_model, DeepSeekChatModel)


def test_strip_gemma_thought_channels_preserves_code_and_removes_raw_tags() -> None:
    raw = (
        "<|channel>thought\nPlan imports first.\n<channel|>"
        "```python\nx = '<|channel>literal'\n```\nAnswer."
    )
    cleaned = strip_gemma_thought_channels(raw)
    assert "Plan imports first." not in cleaned
    assert "<|channel>thought" not in cleaned
    assert "x = '<|channel>literal'" in cleaned
    assert cleaned.endswith("Answer.")

    nested_and_tilde = (
        "<|channel>thought\n```python\nsecret = 1\n```\n<channel|>"
        "~~~python\ny = '<|channel>thought\nhi\n<channel|>'\n~~~\nDone."
    )
    cleaned_tilde = strip_gemma_thought_channels(nested_and_tilde)
    assert "secret = 1" not in cleaned_tilde
    assert "y = '<|channel>thought\nhi\n<channel|>'" in cleaned_tilde
    assert cleaned_tilde.endswith("Done.")


def test_format_local_backend_error_gives_actionable_commands(tmp_path: Path) -> None:
    cfg = resolve_backend_config(
        backend="vllm", profile="e4b", env_path=tmp_path / "empty.env"
    )
    msg = format_local_backend_error(ConnectionRefusedError("refused"), cfg)
    assert "serve_vllm.sh" in msg
    assert "serve_llama_gguf.sh" in msg
    assert "--backend deepseek" in msg


def test_resolve_backend_accepts_local_alias_and_validates_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CONSULTANT_BACKEND", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CONSULTANT_BACKEND=local\nLOCAL_LLM_CONTEXT_SIZE=4096\n",
        encoding="utf-8",
    )
    before_env = dict(os.environ)

    cfg = resolve_backend_config(env_path=env_file)
    assert cfg.backend == "vllm"
    assert cfg.context_size == 4096
    assert dict(os.environ) == before_env

    with pytest.raises(ValueError, match="context_size"):
        resolve_backend_config(context_size=0, env_path=env_file)
    with pytest.raises(ValueError, match="max_tokens"):
        resolve_backend_config(max_tokens=-5, env_path=env_file)
    with pytest.raises(ValueError, match="backend"):
        resolve_backend_config(backend="unknown", env_path=env_file)
    with pytest.raises(ValueError, match="profile"):
        resolve_backend_config(profile="e99b", env_path=env_file)
