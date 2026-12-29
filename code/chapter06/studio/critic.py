"""OpenJudge Critic (`py-openjudge==0.2.5`) chấm bài viết kỹ thuật + mã Python.

Lưu ý:
- KHÔNG import `openjudge.graders.text.similarity` vì module đó kéo `jieba` gây `SyntaxWarning` trên Python 3.12.
- Mọi lỗi API / parse JSON (`GraderError` hoặc `reason` bắt đầu bằng `"Evaluation error:"`)
  đều được báo tường minh (`score=None`, `ok=False`, `error=...`), KHÔNG âm thầm biến thành `0.0`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

from shared.config import DEFAULT_DEEPSEEK_MODEL, load_deepseek_credential

DEEPSEEK_OPENAI_BASE_URL = "https://api.deepseek.com"
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)


def create_openjudge_deepseek_model(
    model_name: str | None = None,
    *,
    temperature: float = 0.0,
    env_path: Path | None = None,
) -> Any:
    """Khởi tạo `openjudge.models.openai_chat_model.OpenAIChatModel` trỏ tới DeepSeek API."""
    from openjudge.models.openai_chat_model import OpenAIChatModel

    credential = load_deepseek_credential(env_path=env_path)
    resolved_model = model_name or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL
    return OpenAIChatModel(
        model=resolved_model,
        api_key=credential.api_key.get_secret_value(),
        base_url=DEEPSEEK_OPENAI_BASE_URL,
        stream=False,
        temperature=temperature,
    )


def parse_openjudge_score(result: Any) -> tuple[float | None, str, str | None]:
    """Tách `(score, reason, error)` và phát hiện lỗi OpenJudge kể cả khi lỗi bị bọc thành `score=0.0`."""
    reason = str(getattr(result, "reason", "") or "")
    raw_error = getattr(result, "error", None)
    if raw_error:
        err_text = str(raw_error)
        return None, reason or f"Evaluation error: {err_text}", err_text
    if type(result).__name__ == "GraderError":
        err_text = reason or "OpenJudge returned GraderError"
        return None, err_text, err_text
    if reason.startswith("Evaluation error:"):
        return None, reason, reason
    raw_score = getattr(result, "score", None)
    if raw_score is None:
        return None, reason or "Missing score", "OpenJudge returned score=None"
    return float(raw_score), reason, None


def _compute_deterministic_checks(draft: str) -> dict[str, Any]:
    """Các kiểm tra cấu trúc xác định (offline) trước khi gọi LLM judge."""
    code_blocks = _CODE_BLOCK_RE.findall(draft or "")
    has_code_example = len(code_blocks) > 0
    has_usage_example = any(
        kw in block for block in code_blocks for kw in ("acquire", "try_acquire", "asyncio.run", "main")
    )
    lower = (draft or "").lower()
    has_edge_cases = any(
        kw in lower for kw in ("edge", "bẫy", "deadlock", "monotonic", "race condition", "lỗi")
    )
    word_count = len((draft or "").split())
    return {
        "has_code_example": has_code_example,
        "code_block_count": len(code_blocks),
        "has_usage_example": has_usage_example,
        "has_edge_cases": has_edge_cases,
        "word_count": word_count,
    }


async def evaluate_editorial_draft(
    brief: str,
    draft: str,
    *,
    code_text: str = "",
    use_llm_judge: bool = True,
    language: Literal["en", "zh"] = "en",
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Đánh giá bài viết kỹ thuật (+ code nếu có) bằng OpenJudge graders.

    Kết hợp:
    - Offline: `SyntaxCheckGrader` & `CodeStyleGrader` (OpenJudge) + kiểm tra cấu trúc bài viết.
    - Online (`use_llm_judge=True`): `ResponseCompletenessGrader`, `InstructionFollowingGrader`,
      và `CodeBugDetectionGrader` (nếu có mã Python).
    """
    from openjudge.graders.code.code_style import CodeStyleGrader
    from openjudge.graders.code.syntax_checker import SyntaxCheckGrader

    target_code_md = draft
    if code_text.strip():
        target_code_md = f"{draft}\n\n```python\n{code_text}\n```"

    syntax_res = await SyntaxCheckGrader().aevaluate(response=target_code_md)
    style_res = await CodeStyleGrader().aevaluate(response=target_code_md)
    syntax_score, syntax_reason, syntax_err = parse_openjudge_score(syntax_res)
    style_score, style_reason, style_err = parse_openjudge_score(style_res)

    checks = _compute_deterministic_checks(draft)
    feedback: list[str] = []
    if not checks["has_code_example"]:
        feedback.append("Thiếu ví dụ mã Python thực thi trong block ```python ... ```.")
    if checks["has_code_example"] and not checks["has_usage_example"]:
        feedback.append("Ví dụ code chưa minh họa cách gọi thực tế (`acquire`/`try_acquire`/`asyncio.run`).")
    if not checks["has_edge_cases"]:
        feedback.append("Thiếu mục phân tích edge-case (`tokens > capacity`, `time.monotonic()`, `asyncio.Lock`).")
    if checks["word_count"] < 120:
        feedback.append(f"Bài viết quá ngắn ({checks['word_count']} từ), cần giải thích nguyên lý rõ hơn.")
    if syntax_score is not None and syntax_score < 1.0:
        feedback.append(f"SyntaxCheckGrader ({syntax_score:.2f}): {syntax_reason}")
    if style_score is not None and style_score < 0.9:
        feedback.append(f"CodeStyleGrader ({style_score:.2f}): {style_reason}")

    # Tách rõ điểm nội dung (content_score) và điểm mã nguồn (code_score) trên thang 1..5
    # để so sánh Vòng 1 (không code) vs Vòng 2 (có code) minh bạch, công bằng.
    content_points = 1.0
    if checks["has_edge_cases"]:
        content_points += 2.0
    if checks["word_count"] >= 150:
        content_points += 2.0
    offline_content_score = round(min(5.0, max(1.0, content_points)), 2)

    has_code_to_score = checks["has_code_example"] or bool(code_text.strip())
    offline_code_vals: list[float] = []
    if has_code_to_score:
        for s in (syntax_score, style_score):
            if s is not None:
                offline_code_vals.append(1.0 + 4.0 * min(1.0, max(0.0, s)))
    offline_code_score: float | None = (
        round(sum(offline_code_vals) / len(offline_code_vals), 2)
        if offline_code_vals and not (syntax_err or style_err)
        else None
    )

    # Điểm cấu trúc offline quy đổi về thang 1..5 với trọng số KHÔNG chồng lấp:
    # - Nội dung văn xuôi (tối đa +2.0): edge-case (+1.0), độ dài >= 150 từ (+1.0)
    # - Mã nguồn (tối đa +2.0): SyntaxCheckGrader (+1.0), CodeStyleGrader (+1.0)
    # Không cộng thưởng riêng `has_code_example` vì cả hai code grader đều đã trả 0 khi thiếu code.
    offline_points = 1.0
    if checks["has_edge_cases"]:
        offline_points += 1.0
    if checks["word_count"] >= 150:
        offline_points += 1.0
    if syntax_score is not None and syntax_score > 0:
        offline_points += min(1.0, syntax_score)
    if style_score is not None and style_score > 0:
        offline_points += min(1.0, style_score)
    offline_score = round(min(5.0, max(1.0, offline_points)), 2)

    errors: list[str] = [e for e in (syntax_err, style_err) if e]
    scores: dict[str, dict[str, Any]] = {
        "syntax_check": {"score": syntax_score, "scale": "0..1", "reason": syntax_reason, "error": syntax_err},
        "code_style": {"score": style_score, "scale": "0..1", "reason": style_reason, "error": style_err},
    }

    if not use_llm_judge:
        return {
            "backend": "openjudge:offline",
            "ok": not errors,
            "error": "; ".join(errors) if errors else None,
            "overall_score": offline_score,
            "offline_score": offline_score,
            "content_score": offline_content_score,
            "code_score": offline_code_score,
            "checks": checks,
            "scores": scores,
            "feedback": feedback,
        }

    from openjudge.graders.agent.response.response_completeness import ResponseCompletenessGrader
    from openjudge.graders.code.code_bug_detection import CodeBugDetectionGrader
    from openjudge.graders.common.instruction_following import InstructionFollowingGrader
    from openjudge.models.schema.prompt_template import LanguageEnum

    combined_response = draft
    if code_text.strip():
        combined_response = (
            f"### File: article.md\n\n{draft.strip()}\n\n"
            f"### File: rate_limiter.py\n\n```python\n{code_text.strip()}\n```"
        )

    lang_enum = LanguageEnum.ZH if language == "zh" else LanguageEnum.EN
    judge_model = create_openjudge_deepseek_model(env_path=env_path)
    llm_vals: list[float] = []
    content_vals: list[float] = []
    code_vals: list[float] = list(offline_code_vals)
    content_errors: list[str] = []
    code_errors: list[str] = [e for e in (syntax_err, style_err) if e]
    code_for_bugs = ""
    try:
        comp_grader = ResponseCompletenessGrader(model=judge_model, language=lang_enum)
        inst_grader = InstructionFollowingGrader(model=judge_model, language=lang_enum)

        comp_res = await comp_grader.aevaluate(query=brief, response=combined_response)
        inst_res = await inst_grader.aevaluate(
            instruction="Follow every structural, API naming, code example, and edge-case requirement in the editorial brief.",
            query=brief,
            response=combined_response,
        )
        comp_score, comp_reason, comp_err = parse_openjudge_score(comp_res)
        inst_score, inst_reason, inst_err = parse_openjudge_score(inst_res)

        scores["response_completeness"] = {
            "score": comp_score,
            "scale": "1..5",
            "reason": comp_reason,
            "error": comp_err,
        }
        scores["instruction_following"] = {
            "score": inst_score,
            "scale": "1..5",
            "reason": inst_reason,
            "error": inst_err,
        }
        content_errors.extend(e for e in (comp_err, inst_err) if e)
        errors.extend(content_errors)

        if comp_score is not None and comp_score < 4.0:
            feedback.append(f"ResponseCompleteness ({comp_score:.1f}/5): {comp_reason}")
        if inst_score is not None and inst_score < 4.0:
            feedback.append(f"InstructionFollowing ({inst_score:.1f}/5): {inst_reason}")

        content_vals = [v for v in (comp_score, inst_score) if v is not None]
        llm_vals = list(content_vals)
        code_for_bugs = code_text.strip() or "\n\n".join(_CODE_BLOCK_RE.findall(draft or ""))
        if code_for_bugs:
            bug_grader = CodeBugDetectionGrader(model=judge_model, language=lang_enum)
            bug_res = await bug_grader.aevaluate(query=brief, response=code_for_bugs)
            bug_score, bug_reason, bug_err = parse_openjudge_score(bug_res)
            scores["code_bug_detection"] = {
                "score": bug_score,
                "scale": "1..5",
                "reason": bug_reason,
                "error": bug_err,
            }
            if bug_err:
                code_errors.append(bug_err)
                errors.append(bug_err)
            elif bug_score is not None:
                llm_vals.append(bug_score)
                code_vals.append(bug_score)
                if bug_score < 4.0:
                    feedback.append(f"CodeBugDetection ({bug_score:.1f}/5): {bug_reason}")
    finally:
        client = getattr(judge_model, "client", None)
        if client is not None and hasattr(client, "close"):
            await client.close()

    content_score: float | None = (
        round(sum(content_vals) / len(content_vals), 2)
        if content_vals and not content_errors
        else None
    )
    code_score: float | None = (
        round(sum(code_vals) / len(code_vals), 2)
        if code_for_bugs and code_vals and not code_errors
        else None
    )
    if errors:
        overall_score: float | None = None
    else:
        combined = [*llm_vals, offline_score]
        overall_score = round(sum(combined) / len(combined), 2)

    return {
        "backend": "openjudge:hybrid_llm",
        "ok": not errors,
        "error": "; ".join(errors) if errors else None,
        "overall_score": overall_score,
        "offline_score": offline_score,
        "content_score": content_score,
        "code_score": code_score,
        "checks": checks,
        "scores": scores,
        "feedback": feedback,
    }


def format_critic_report(report: dict[str, Any]) -> str:
    """Định dạng kết quả evaluate_editorial_draft thành bảng Markdown gọn."""
    content_txt = f"{report['content_score']}/5" if report.get("content_score") is not None else "N/A"
    code_txt = f"{report['code_score']}/5" if report.get("code_score") is not None else "N/A"
    lines = [
        f"Critic backend: `{report['backend']}` | ok: `{report['ok']}` | "
        f"overall: `{report['overall_score']}`/5 | content: `{content_txt}` | code: `{code_txt}`",
    ]
    if report["error"]:
        lines.append(f"- ERROR: {report['error']}")
    lines.append("")
    lines.append("| Grader | Điểm | Thang | Ghi chú |")
    lines.append("| --- | --- | --- | --- |")
    for name, item in report["scores"].items():
        short_reason = (item["reason"] or "").replace("\n", " ")[:120]
        lines.append(f"| `{name}` | {item['score']} | {item['scale']} | {short_reason} |")
    if report["feedback"]:
        lines.append("")
        lines.append("**Góp ý sửa đổi:**")
        for fb in report["feedback"]:
            lines.append(f"- {fb}")
    return "\n".join(lines)
