"""CLI 6 lệnh cho AI-Agent Consultant (`index`, `probe`, `consult`, `blueprint`, `console`, `serve`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from agentscope.console import launch_console
from agentscope.message import Msg, TextBlock, UserMsg
from agentscope.workspace import LocalWorkspace

from final_project.consultant.config import (
    BackendConfig,
    DEFAULT_OUTPUTS_DIR,
    create_consultant_model,
    format_local_backend_error,
    resolve_backend_config,
)
from final_project.consultant.indexer import CourseIndexer, DEFAULT_INDEX_DIR
from final_project.consultant.memory import (
    ConsultantMemoryManager,
    ConsultationStore,
)
from final_project.consultant.pipeline import (
    _safe_close_auto_middleware,
    create_fast_consult_agent,
    run_deep_blueprint,
    run_fast_consult,
)
from final_project.consultant.service import create_consultant_app

__all__ = [
    "build_parser",
    "main",
    "probe_backend",
]


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=("vllm", "local", "deepseek"),
        default=None,
        help="Backend LLM (`vllm`/`local` hoặc `deepseek`).",
    )
    parser.add_argument(
        "--profile",
        choices=("e4b", "e2b"),
        default=None,
        help="Profile mô hình cục bộ (`e4b` hoặc `e2b`).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ghi đè tên model cụ thể.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Ghi đè OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--context-size",
        type=int,
        default=None,
        help="Ghi đè context window (token).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Ghi đè max_tokens đầu ra.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Ghi đè temperature (0.0..2.0).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help=f"Thư mục chỉ mục Hybrid RAG (mặc định: {DEFAULT_INDEX_DIR}).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help=f"Đường dẫn SQLite session store (mặc định: {DEFAULT_OUTPUTS_DIR / 'consultant.db'}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help=f"Thư mục làm việc/memory/blueprints (mặc định: {DEFAULT_OUTPUTS_DIR}).",
    )
    parser.add_argument(
        "--user-id",
        type=str,
        default="default",
        help="Định danh người dùng cô lập dữ liệu (mặc định: 'default').",
    )


def build_parser() -> argparse.ArgumentParser:
    """Xây dựng `ArgumentParser` hỗ trợ đủ 6 lệnh: `index`, `probe`, `consult`, `blueprint`, `console`, `serve`."""
    parser = argparse.ArgumentParser(
        prog="consultant",
        description="AI-Agent Consultant trên AgentScope 2.0.13 (vLLM local <-> DeepSeek Cloud).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_index = subparsers.add_parser(
        "index",
        help="Xây dựng chỉ mục Hybrid RAG (ZvecStore + BM25) và ApiSymbolIndex.",
    )
    p_index.add_argument(
        "--force",
        action="store_true",
        help="Ép lập lại toàn bộ chỉ mục thay vì dùng cache.",
    )
    p_index.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help=f"Thư mục lưu chỉ mục (mặc định: {DEFAULT_INDEX_DIR}).",
    )
    p_index.add_argument(
        "--json",
        action="store_true",
        help="In thống kê dưới dạng JSON.",
    )

    p_probe = subparsers.add_parser(
        "probe",
        help="Kiểm tra endpoint OpenAI-compatible `/v1/models` và gọi tool thử nghiệm.",
    )
    _add_backend_args(p_probe)
    p_probe.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Timeout HTTP tính bằng giây (mặc định: 15.0).",
    )
    p_probe.add_argument(
        "--skip-tool-check",
        action="store_true",
        help="Chỉ kiểm tra `/v1/models`, bỏ qua bước gọi tool thử.",
    )
    p_probe.add_argument(
        "--json",
        action="store_true",
        help="In kết quả dưới dạng JSON.",
    )

    p_consult = subparsers.add_parser(
        "consult",
        help="Tư vấn nhanh chỉ đọc kèm trích dẫn `docs/...` / `code/...`.",
    )
    p_consult.add_argument("question", type=str, help="Câu hỏi tư vấn.")
    _add_backend_args(p_consult)
    p_consult.add_argument(
        "--remember",
        action="store_true",
        help="Lưu thẻ ký ức 0-LLM vào ReMe sau khi trả lời.",
    )
    p_consult.add_argument(
        "--auto-memory",
        action="store_true",
        help="Bật ReMeMiddleware có LLM tự động ghi nhớ trong phiên.",
    )
    p_consult.add_argument(
        "--json",
        action="store_true",
        help="In kết quả dưới dạng JSON.",
    )

    p_blueprint = subparsers.add_parser(
        "blueprint",
        help="Chạy pipeline SOPEngine 4 bước sinh BLUEPRINT.md và mã Standalone đã kiểm chứng.",
    )
    p_blueprint.add_argument("request", type=str, help="Mô tả AI Agent cần thiết kế.")
    _add_backend_args(p_blueprint)
    p_blueprint.add_argument(
        "--judge",
        action="store_true",
        help="Chạy thêm bước chấm điểm OpenJudge sau khi VERIFIED.",
    )
    p_blueprint.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Thư mục xuất blueprint (tùy chọn).",
    )
    p_blueprint.add_argument(
        "--max-repair-rounds",
        type=int,
        default=2,
        help="Số vòng tự sửa tối đa khi verifier báo lỗi (mặc định: 2).",
    )
    p_blueprint.add_argument(
        "--no-bwrap",
        action="store_true",
        help="Tắt Bubblewrap và dùng fallback cục bộ cho Layer 2.",
    )
    p_blueprint.add_argument(
        "--json",
        action="store_true",
        help="In kết quả dưới dạng JSON.",
    )

    p_console = subparsers.add_parser(
        "console",
        help="Mở giao diện chat tương tác với FastConsultAgent (`launch_console`).",
    )
    _add_backend_args(p_console)
    p_console.add_argument(
        "--auto-memory",
        action="store_true",
        help="Bật ReMeMiddleware có LLM tự động ghi nhớ trong phiên.",
    )

    p_serve = subparsers.add_parser(
        "serve",
        help="Chạy FastAPI Consultant Service (`create_consultant_app`) qua uvicorn.",
    )
    _add_backend_args(p_serve)
    p_serve.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Địa chỉ bind (mặc định: 127.0.0.1).",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Cổng HTTP (mặc định: 8080 để tránh trùng cổng 8000 của vLLM).",
    )
    p_serve.add_argument(
        "--no-bwrap",
        action="store_true",
        help="Tắt Bubblewrap cho endpoint blueprint.",
    )
    p_serve.add_argument(
        "--no-local-embedding-reme",
        action="store_true",
        help="Tắt local embedding ONNX trong ReMe.",
    )

    return parser


def _resolve_cfg_from_args(args: argparse.Namespace) -> BackendConfig:
    return resolve_backend_config(
        backend=args.backend,
        profile=args.profile,
        model=args.model,
        base_url=args.base_url,
        context_size=args.context_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )


async def probe_backend(
    config: BackendConfig,
    *,
    timeout: float = 15.0,
    skip_tool_check: bool = False,
) -> dict[str, Any]:
    """Kiểm tra `/v1/models` và tùy chọn gửi một yêu cầu tool-call nhỏ tới backend."""
    headers: dict[str, str] = {}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    result: dict[str, Any] = {
        "ok": False,
        "backend": config.backend,
        "profile": config.profile,
        "base_url": config.base_url,
        "model": config.model,
        "models_available": [],
        "model_found": False,
        "tool_check": "skipped" if skip_tool_check else "pending",
        "error": None,
    }
    base = config.base_url.rstrip("/")

    async with httpx.AsyncClient(timeout=timeout) as client:
        models_resp = await client.get(f"{base}/models", headers=headers)
        models_resp.raise_for_status()
        models_payload = models_resp.json()
        model_ids = [
            str(item.get("id", ""))
            for item in models_payload.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]
        result["models_available"] = model_ids
        result["model_found"] = bool(model_ids) and config.model in model_ids

        if not skip_tool_check:
            chat_payload: dict[str, Any] = {
                "model": config.model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Call ping_probe with target='health'.",
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "ping_probe",
                            "description": "Read-only probe tool.",
                            "parameters": {
                                "type": "object",
                                "properties": {"target": {"type": "string"}},
                                "required": ["target"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 128,
                "temperature": 0.0,
                "parallel_tool_calls": config.parallel_tool_calls,
            }
            chat_resp = await client.post(
                f"{base}/chat/completions",
                headers=headers,
                json=chat_payload,
            )
            chat_resp.raise_for_status()
            chat_data = chat_resp.json()
            choices = chat_data.get("choices") or []
            message = choices[0].get("message", {}) if choices else {}
            tool_calls = message.get("tool_calls") or []
            result["tool_check"] = "tool_call" if tool_calls else "text_response"
            result["tool_calls_count"] = len(tool_calls)

    result["ok"] = bool(result["model_found"])
    if not result["model_found"]:
        result["error"] = (
            f"Model {config.model!r} not found in /models response: "
            f"{result['models_available']}"
        )
    return result


async def _run_index(args: argparse.Namespace) -> int:
    indexer = CourseIndexer(index_dir=args.index_dir)
    stats = await indexer.build(force=args.force)
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        print(
            f"Index ready: dir={indexer.index_dir}, "
            f"files={stats['files_indexed']}, chunks={stats['total_chunks']}, "
            f"rebuilt={stats['rebuilt']}, backend={stats.get('backend_mode', 'unknown')}"
        )
    return 0


async def _run_probe(args: argparse.Namespace) -> int:
    cfg = _resolve_cfg_from_args(args)
    try:
        report = await probe_backend(
            cfg,
            timeout=args.timeout,
            skip_tool_check=args.skip_tool_check,
        )
    except (httpx.HTTPError, ConnectionError, OSError) as exc:
        msg = (
            format_local_backend_error(exc, cfg)
            if cfg.backend == "vllm"
            else f"Probe failed for {cfg.backend} ({cfg.base_url}): {type(exc).__name__}: {exc}"
        )
        print(msg, file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        status_label = "OK" if report["ok"] else "WARN"
        print(
            f"[{status_label}] backend={report['backend']} model={report['model']} "
            f"base_url={report['base_url']} tool_check={report['tool_check']} "
            f"models={len(report['models_available'])}"
        )
        if report["error"]:
            print(report["error"], file=sys.stderr)
    return 0 if report["ok"] else 1


async def _run_consult(args: argparse.Namespace) -> int:
    cfg = _resolve_cfg_from_args(args)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else DEFAULT_OUTPUTS_DIR
    db_path = Path(args.db_path).resolve() if args.db_path else (work_dir / "consultant.db")
    indexer = CourseIndexer(index_dir=args.index_dir)
    store = ConsultationStore(db_path)
    memory_manager = ConsultantMemoryManager(work_dir / "memory")
    try:
        result = await run_fast_consult(
            args.question,
            config=cfg,
            indexer=indexer,
            store=store,
            memory_manager=memory_manager,
            user_id=args.user_id,
            remember=args.remember,
            auto_memory=args.auto_memory,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        await memory_manager.close()

    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(result.answer)
        if result.citations:
            print("\nTrích dẫn:")
            for cite in result.citations:
                print(f"- {cite}")
        print(
            f"\n[session={result.session_id} backend={result.backend} "
            f"model={result.model} latency={result.latency_s}s "
            f"remembered={result.remembered}]"
        )
    return 0


async def _run_blueprint(args: argparse.Namespace) -> int:
    cfg = _resolve_cfg_from_args(args)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else DEFAULT_OUTPUTS_DIR
    db_path = Path(args.db_path).resolve() if args.db_path else (work_dir / "consultant.db")
    indexer = CourseIndexer(index_dir=args.index_dir)
    store = ConsultationStore(db_path)
    memory_manager = ConsultantMemoryManager(work_dir / "memory")
    try:
        result = await run_deep_blueprint(
            args.request,
            output_dir=args.out_dir,
            config=cfg,
            indexer=indexer,
            store=store,
            memory_manager=memory_manager,
            user_id=args.user_id,
            enable_judge=args.judge,
            max_repair_rounds=args.max_repair_rounds,
            prefer_bwrap=not args.no_bwrap,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        await memory_manager.close()

    if args.json:
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    else:
        print(
            f"[{result.status}] session={result.session_id} sop_phase={result.sop_phase} "
            f"attempts={result.attempts_used} output_dir={result.output_dir}"
        )
        if result.generated_files:
            print("Files: " + ", ".join(result.generated_files))
    return 0 if result.status == "VERIFIED" else 1


async def _fallback_readline_loop(agent: Any) -> None:
    """Vòng lặp tương tác đơn giản dự phòng khi terminal không hỗ trợ `launch_console`."""
    print("Đang chạy chế độ console dự phòng (gõ 'exit' hoặc Ctrl+D để thoát).")
    while True:
        try:
            line = await asyncio.to_thread(input, "you> ")
        except EOFError:
            print()
            break
        cleaned = line.strip()
        if not cleaned:
            continue
        if cleaned.lower() in {"exit", "quit"}:
            break
        final_msg: Msg | None = None
        async for ev in agent.reply_stream(
            UserMsg(name="user", content=cleaned),
            yield_final_msg=True,
        ):
            if isinstance(ev, Msg):
                final_msg = ev
        if final_msg is not None:
            parts = [
                blk.text
                for blk in (final_msg.content or [])
                if isinstance(blk, TextBlock)
            ]
            print("consultant>", "".join(parts))


async def _run_console(args: argparse.Namespace) -> int:
    cfg = _resolve_cfg_from_args(args)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else DEFAULT_OUTPUTS_DIR
    indexer = CourseIndexer(index_dir=args.index_dir)
    if indexer._chunks is None and not indexer.chunks_path.is_file():
        await indexer.build(force=False)

    memory_manager = ConsultantMemoryManager(work_dir / "memory")
    model = create_consultant_model(cfg)
    agent = create_fast_consult_agent(
        model,
        indexer,
        memory_manager,
        user_id=args.user_id,
        offload_dir=work_dir / "offload" / "console",
        auto_memory=args.auto_memory,
    )
    offloader = agent.offloader if isinstance(agent.offloader, LocalWorkspace) else None
    try:
        if offloader is not None:
            await offloader.initialize()
        try:
            await launch_console(agent)
        except (NotImplementedError, OSError):
            await _fallback_readline_loop(agent)
    finally:
        if args.auto_memory:
            await _safe_close_auto_middleware(memory_manager, agent)
        if offloader is not None:
            await offloader.close()
        await memory_manager.close()
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    cfg = _resolve_cfg_from_args(args)
    work_dir = Path(args.work_dir).resolve() if args.work_dir else DEFAULT_OUTPUTS_DIR
    db_path = Path(args.db_path).resolve() if args.db_path else (work_dir / "consultant.db")
    app = create_consultant_app(
        db_path=db_path,
        work_dir=work_dir,
        index_dir=args.index_dir,
        config=cfg,
        use_local_embedding_reme=not args.no_local_embedding_reme,
        prefer_bwrap=not args.no_bwrap,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Điểm vào chính của CLI AI-Agent Consultant."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "index":
            return asyncio.run(_run_index(args))
        if args.command == "probe":
            return asyncio.run(_run_probe(args))
        if args.command == "consult":
            return asyncio.run(_run_consult(args))
        if args.command == "blueprint":
            return asyncio.run(_run_blueprint(args))
        if args.command == "console":
            return asyncio.run(_run_console(args))
        if args.command == "serve":
            return _run_serve(args)
    except KeyboardInterrupt:
        return 130
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
