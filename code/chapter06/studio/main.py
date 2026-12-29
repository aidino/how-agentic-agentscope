"""CLI entry point cho Tech Editorial & Code Studio (Chương 6).

Ví dụ chạy:
  uv run python -m chapter06.studio.main --mode team
  uv run python -m chapter06.studio.main --mode sop
  uv run python -m chapter06.studio.main --mode critic --offline
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from agentscope.message import UserMsg

from .agents import DEFAULT_BRIEF_PATH, DEFAULT_STUDIO_OUTPUT_DIR
from .critic import evaluate_editorial_draft, format_critic_report
from .reconciler import format_reconciliation_report, reconcile_artifacts
from .sop_workflow import build_editorial_sop
from .team_workflow import build_editorial_team, run_editorial_team


async def _run_team_mode(brief_path: Path, workspace_dir: Path, *, verbose: bool) -> None:
    brief = brief_path.read_text(encoding="utf-8")
    team = build_editorial_team(workspace_dir)
    metrics = await run_editorial_team(team, brief, verbose=verbose)
    print(f"\n[TEAM METRICS] {metrics}")
    doc_p = workspace_dir / "article.md"
    code_p = workspace_dir / "rate_limiter.py"
    if doc_p.is_file() and code_p.is_file():
        print("\n" + format_reconciliation_report(reconcile_artifacts(doc_p, code_p)))


async def _run_sop_mode(brief_path: Path, workspace_dir: Path) -> None:
    brief = brief_path.read_text(encoding="utf-8")
    engine = build_editorial_sop(workspace_dir)
    async for evt in engine.reply_stream(UserMsg(name="user", content=brief)):
        name = getattr(evt, "name", None)
        if name in ("SOP_STEP_STARTED", "SOP_STEP_ENDED"):
            print(f"[{name}] {getattr(evt, 'value', {})}")
    print(f"\n[SOP FINAL PHASE] {engine.phase.value}")


async def _run_critic_mode(brief_path: Path, workspace_dir: Path, *, offline: bool) -> None:
    brief = brief_path.read_text(encoding="utf-8")
    doc_p = workspace_dir / "article.md"
    code_p = workspace_dir / "rate_limiter.py"
    if not doc_p.is_file():
        print(f"Chưa có {doc_p}. Hãy chạy --mode team hoặc --mode sop trước.")
        return
    draft = doc_p.read_text(encoding="utf-8")
    code = code_p.read_text(encoding="utf-8") if code_p.is_file() else ""
    report = await evaluate_editorial_draft(brief, draft, code_text=code, use_llm_judge=not offline)
    print(format_critic_report(report))


def main() -> None:
    parser = argparse.ArgumentParser(description="Tech Editorial & Code Studio (Ch 6)")
    parser.add_argument("--mode", choices=["team", "sop", "critic"], default="team")
    parser.add_argument("--brief", type=Path, default=DEFAULT_BRIEF_PATH)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_STUDIO_OUTPUT_DIR)
    parser.add_argument("--offline", action="store_true", help="Dùng OpenJudge offline ở chế độ critic")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.mode == "team":
        asyncio.run(_run_team_mode(args.brief, args.workspace, verbose=args.verbose))
    elif args.mode == "sop":
        asyncio.run(_run_sop_mode(args.brief, args.workspace))
    else:
        asyncio.run(_run_critic_mode(args.brief, args.workspace, offline=args.offline))


if __name__ == "__main__":
    main()
