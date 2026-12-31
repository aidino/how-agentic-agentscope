"""Kiểm thử tích hợp thật (live) cho AI-Agent Consultant.

Chuyển backend qua biến môi trường `CONSULTANT_TEST_BACKEND` (`vllm` hoặc `deepseek`):
- `CONSULTANT_TEST_BACKEND=vllm uv run pytest code/final_project/tests/test_final_live.py -v -s`
- `CONSULTANT_TEST_BACKEND=deepseek uv run pytest code/final_project/tests/test_final_live.py -v -s`

Khi backend là `vllm` (hoặc `local`) và `LOCAL_LLM_MODEL` / `VLLM_MODEL` chưa được đặt,
suite tự động phân giải model ID đang phục vụ từ `GET /v1/models` để dùng chung cho cả
`vLLM` và dự phòng **2B** `llama-server` GGUF mà không sửa code.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import httpx
import pytest

from final_project.consultant.config import (
    DEFAULT_OUTPUTS_DIR,
    BackendConfig,
    resolve_backend_config,
)
from final_project.consultant.indexer import CourseIndexer
from final_project.consultant.memory import ConsultantMemoryManager, ConsultationStore
from final_project.consultant.pipeline import run_deep_blueprint, run_fast_consult
from shared.config import has_deepseek_api_key, read_env_value

_LIVE_TRACES_DIR = DEFAULT_OUTPUTS_DIR / "live_traces"
_SERVER_MONITOR_REQUEST = (
    "Tôi muốn làm một AI Agent kết nối và theo dõi server của tôi bằng kiến thức khóa học này"
)
_FAST_CONSULT_QUESTION = (
    "Theo giáo trình how-agentic-agentscope, tôi nên dùng chương nào và API thật nào "
    "của AgentScope 2.0.13 để làm AI Agent kết nối và theo dõi server an toàn bằng sandbox?"
)
_COURSE_REF_RE = re.compile(
    r"(?:docs|code)/[A-Za-z0-9_./-]+\.(?:md|py)|(?:chương|chapter)\s*0?\d+",
    re.IGNORECASE,
)


def _selected_backend() -> Literal["vllm", "deepseek"]:
    raw = (os.environ.get("CONSULTANT_TEST_BACKEND") or "vllm").strip().lower()
    if raw in {"vllm", "local"}:
        return "vllm"
    if raw == "deepseek":
        return "deepseek"
    raise ValueError(
        f"Unsupported CONSULTANT_TEST_BACKEND={raw!r}. Expected 'vllm' (or 'local') or 'deepseek'."
    )


def _probe_local_model_info(base_url: str, api_key: str) -> tuple[str | None, int | None]:
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{base_url.rstrip('/')}/models", headers=headers)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("data") or []:
                if isinstance(item, dict) and item.get("id"):
                    meta = item.get("meta")
                    raw_ctx = meta.get("n_ctx") if isinstance(meta, dict) else None
                    n_ctx = int(raw_ctx) if isinstance(raw_ctx, int) and raw_ctx > 0 else None
                    return str(item["id"]), n_ctx
    except Exception:
        return None, None
    return None, None


def _resolve_live_config_or_skip() -> BackendConfig:
    backend = _selected_backend()
    max_tokens_env = os.environ.get("CONSULTANT_LIVE_MAX_TOKENS")
    max_tokens = int(max_tokens_env) if max_tokens_env else None

    if backend == "deepseek":
        if not has_deepseek_api_key():
            pytest.skip("Thiếu DEEPSEEK_API_KEY trong môi trường hoặc .env.")
        return resolve_backend_config(backend="deepseek", max_tokens=max_tokens)

    base_cfg = resolve_backend_config(backend="vllm", max_tokens=max_tokens)
    served_model, served_ctx = _probe_local_model_info(base_cfg.base_url, base_cfg.api_key)
    if served_model is None:
        pytest.skip(
            f"Local OpenAI-compatible server không phản hồi tại {base_cfg.base_url}. "
            "Khởi chạy serve_vllm.sh hoặc serve_llama_gguf.sh trước khi chạy live test."
        )

    explicit_model = read_env_value("LOCAL_LLM_MODEL") or read_env_value("VLLM_MODEL")
    resolved_ctx = served_ctx or base_cfg.context_size
    if explicit_model:
        return resolve_backend_config(
            backend="vllm",
            model=explicit_model,
            base_url=base_cfg.base_url,
            context_size=resolved_ctx,
            max_tokens=max_tokens,
        )
    return resolve_backend_config(
        backend="vllm",
        model=served_model,
        base_url=base_cfg.base_url,
        context_size=resolved_ctx,
        max_tokens=max_tokens,
    )


def _save_trace(filename: str, payload: dict[str, object]) -> None:
    _LIVE_TRACES_DIR.mkdir(parents=True, exist_ok=True)
    target = _LIVE_TRACES_DIR / filename
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.mark.asyncio
async def test_live_fast_consult_grounded_citations(tmp_path: Path) -> None:
    """FastConsultAgent trả lời có trích dẫn giáo trình thật và không rò thẻ thought."""
    cfg = _resolve_live_config_or_skip()
    indexer = CourseIndexer()
    store = ConsultationStore(tmp_path / "consultant.db")
    memory_manager = ConsultantMemoryManager(
        tmp_path / "memory", use_local_embedding=False
    )
    try:
        result = await run_fast_consult(
            _FAST_CONSULT_QUESTION,
            config=cfg,
            indexer=indexer,
            store=store,
            memory_manager=memory_manager,
            user_id="live-tester",
            remember=True,
        )
    finally:
        await memory_manager.close()

    _save_trace(f"fast_consult_{cfg.backend}.json", asdict(result))
    print(
        f"\n[FAST CONSULT | backend={result.backend} | model={result.model} | "
        f"latency={result.latency_s}s | citations={len(result.citations)}]\n"
        f"{result.answer[:1200]}\n"
        f"Citations: {result.citations}"
    )

    assert result.answer.strip() != ""
    assert "<|channel>thought" not in result.answer
    assert len(result.citations) >= 1, (
        f"Expected at least 1 grounded docs/ or code/ citation, got: {result.answer[:500]}"
    )
    assert any(c.startswith(("docs/", "code/")) for c in result.citations)


@pytest.mark.asyncio
async def test_live_deep_blueprint_server_monitoring_agent(tmp_path: Path) -> None:
    """SOPEngine 4 bước cho yêu cầu giám sát server: BLUEPRINT trích dẫn + code VERIFIED."""
    cfg = _resolve_live_config_or_skip()
    has_bwrap = shutil.which("bwrap") is not None
    indexer = CourseIndexer()
    store = ConsultationStore(tmp_path / "consultant.db")
    memory_manager = ConsultantMemoryManager(
        tmp_path / "memory", use_local_embedding=False
    )
    out_dir = _LIVE_TRACES_DIR / f"blueprint_server_monitor_{cfg.backend}"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    try:
        result = await run_deep_blueprint(
            _SERVER_MONITOR_REQUEST,
            output_dir=out_dir,
            config=cfg,
            indexer=indexer,
            store=store,
            memory_manager=memory_manager,
            user_id="live-tester",
            max_repair_rounds=2,
            prefer_bwrap=True,
            enable_judge=False,
        )
    finally:
        await memory_manager.close()

    _save_trace(f"deep_blueprint_{cfg.backend}.json", asdict(result))
    print(
        f"\n[DEEP BLUEPRINT | backend={result.backend} | model={result.model} | "
        f"status={result.status} | sop={result.sop_phase} | attempts={result.attempts_used} | "
        f"sandbox={result.verification_report.get('sandbox_mode')} | latency={result.latency_s}s]\n"
        f"Output dir: {result.output_dir}\n"
        f"Files: {result.generated_files}\n"
        f"Issues: {len(result.verification_report.get('issues') or [])}\n"
        f"BLUEPRINT preview:\n{result.blueprint_markdown[:900]}"
    )

    blueprint_path = out_dir / "BLUEPRINT.md"
    assert blueprint_path.is_file()
    blueprint_text = blueprint_path.read_text(encoding="utf-8")
    assert _COURSE_REF_RE.search(blueprint_text), (
        f"BLUEPRINT.md did not cite course chapters/paths:\n{blueprint_text[:500]}"
    )
    for required in ("agent.py", "tools.py", "test_offline.py"):
        assert (out_dir / required).is_file(), f"Missing generated file: {required}"

    assert result.status == "VERIFIED", (
        f"Blueprint ended {result.status} (sop={result.sop_phase}, "
        f"attempts={result.attempts_used}, "
        f"issues={result.verification_report.get('issues')})"
    )
    assert result.verification_report["ok"] is True
    if has_bwrap:
        assert result.verification_report["sandbox_mode"] == "bwrap"
