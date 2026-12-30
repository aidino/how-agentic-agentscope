from __future__ import annotations

import os
from pathlib import Path

import pytest
from agentscope.model import DeepSeekChatModel, OpenAIChatModel

from final_project.consultant.config import (
    DEFAULT_DEEPSEEK_CONTEXT_SIZE,
    LOCAL_PROFILES,
    create_consultant_model,
    format_local_backend_error,
    resolve_backend_config,
    strip_gemma_thought_channels,
    strip_python_thought_channels,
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


def test_strip_gemma_thought_channels_edge_cases_fences_and_crlf() -> None:
    # Empty fenced block followed by a thought marker must still strip the thought marker.
    empty_fence = "```python\n```\n<|channel>thought\nsecret\n<channel|>\nOk."
    cleaned_empty = strip_gemma_thought_channels(empty_fence)
    assert "secret" not in cleaned_empty
    assert cleaned_empty.startswith("```python\n```\n")
    assert cleaned_empty.endswith("Ok.")

    # Mid-line backticks before a thought marker must not open a fenced code block.
    midline_ticks = "Prefix ```midline\n<|channel>thought\nhidden\n<channel|>\nVisible."
    cleaned_midline = strip_gemma_thought_channels(midline_ticks)
    assert "hidden" not in cleaned_midline
    assert cleaned_midline.startswith("Prefix ```midline\n")
    assert cleaned_midline.endswith("Visible.")

    # Inline backtick code at start-of-line has backticks in info-string so must not open a fence.
    inline_code = "```code``` inline.\n<|channel>thought\nhidden\n<channel|>\nEnd."
    cleaned_inline = strip_gemma_thought_channels(inline_code)
    assert "hidden" not in cleaned_inline
    assert cleaned_inline.startswith("```code``` inline.\n")
    assert cleaned_inline.endswith("End.")

    # CRLF fenced blocks keep literal markers inside and strip thought channels outside.
    crlf_text = (
        "```python\r\nx = '<|channel>thought\\nkeep\\n<channel|>'\r\n```\r\n"
        "<|channel>thought\r\nremove me\r\n<channel|>\r\nAfter."
    )
    cleaned_crlf = strip_gemma_thought_channels(crlf_text)
    assert "x = '<|channel>thought\\nkeep\\n<channel|>'" in cleaned_crlf
    assert "remove me" not in cleaned_crlf
    assert cleaned_crlf.endswith("After.")

    # Empty CRLF fence followed by a thought block.
    empty_crlf = "```python\r\n```\r\n<|channel>thought\r\nhidden\r\n<channel|>\r\nDone."
    cleaned_empty_crlf = strip_gemma_thought_channels(empty_crlf)
    assert "hidden" not in cleaned_empty_crlf
    assert cleaned_empty_crlf.endswith("Done.")


def test_strip_python_thought_channels_protects_string_literals_and_comments() -> None:
    raw_python = (
        "<|channel>thought\nPlan imports.\n<channel|>\n"
        "# Comment <|channel>thought keep comment <channel|>\n"
        "SINGLE = 'escaped \\' <|channel>thought keep single <channel|>'\n"
        'PATTERN = "<|channel>thought\\nkeep double\\n<channel|>"\n'
        "DOC = '''<|channel>thought\nkeep triple\n<channel|>'''\n"
        "def ok():\n    return PATTERN\n"
    )
    cleaned = strip_python_thought_channels(raw_python)
    assert "Plan imports." not in cleaned
    assert "# Comment <|channel>thought keep comment <channel|>" in cleaned
    assert "SINGLE = 'escaped \\' <|channel>thought keep single <channel|>'" in cleaned
    assert 'PATTERN = "<|channel>thought\\nkeep double\\n<channel|>"' in cleaned
    assert "DOC = '''<|channel>thought\nkeep triple\n<channel|>'''" in cleaned
    assert "def ok():" in cleaned


def test_create_consultant_model_cross_backend_switches_do_not_leak_model_or_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_CONTEXT_SIZE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("DEEPSEEK_API_KEY=sk-test-fake-key\n", encoding="utf-8")

    # vllm -> deepseek must not leak Gemma model or vLLM context_size/base_url.
    vllm_cfg = resolve_backend_config(
        backend="vllm", profile="e4b", context_size=4096, env_path=env_file
    )
    switched_ds = create_consultant_model(
        vllm_cfg, backend="deepseek", env_path=env_file
    )
    assert isinstance(switched_ds, DeepSeekChatModel)
    assert switched_ds.model == "deepseek-chat"
    assert switched_ds.context_size == DEFAULT_DEEPSEEK_CONTEXT_SIZE

    # deepseek -> vllm must not leak deepseek-chat model, https://api.deepseek.com, or 65536 context.
    ds_cfg = resolve_backend_config(backend="deepseek", env_path=env_file)
    switched_vllm = create_consultant_model(
        ds_cfg, backend="vllm", profile="e2b", env_path=env_file
    )
    assert isinstance(switched_vllm, OpenAIChatModel)
    assert switched_vllm.model == LOCAL_PROFILES["e2b"]["vllm_model"]
    assert switched_vllm.context_size == LOCAL_PROFILES["e2b"]["context_size"]
    assert str(switched_vllm.credential.base_url).rstrip("/") == "http://127.0.0.1:8000/v1"
