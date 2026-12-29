"""Kết hợp Verifiable Reward (tất định) và OpenJudge (`py-openjudge==0.2.5`) LLM-as-a-Judge.

Lưu ý tương thích & an toàn:
- KHÔNG import `openjudge.graders.text.similarity` để tránh `SyntaxWarning` từ `jieba` trên Python 3.12.
- Ưu tiên `DEEPSEEK_MODEL` từ `os.environ` > `.env` > `DEFAULT_DEEPSEEK_MODEL`.
- Luôn đóng `judge_model.client` trong khối `finally`.
- Mọi lỗi `GraderError` / `"Evaluation error:"` được trả tường minh `ok=False, judge_score=None, error=...`,
  KHÔNG âm thầm biến thành `0.0`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from dotenv import dotenv_values

from shared.config import DEFAULT_DEEPSEEK_MODEL, load_deepseek_credential

DEEPSEEK_OPENAI_BASE_URL = "https://api.deepseek.com"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_deepseek_model(model_name: str | None = None, env_path: Path | None = None) -> str:
    """Đọc `DEEPSEEK_MODEL` theo thứ tự ưu tiên: tham số > `env_path` > `os.environ` > `.env` > mặc định."""
    if model_name:
        return model_name
    if env_path is not None and env_path.is_file():
        val = str(dotenv_values(env_path).get("DEEPSEEK_MODEL") or "").strip()
        if val:
            return val
    from_env = str(os.environ.get("DEEPSEEK_MODEL") or "").strip()
    if from_env:
        return from_env
    default_env = _REPO_ROOT / ".env"
    if default_env.is_file():
        val = str(dotenv_values(default_env).get("DEEPSEEK_MODEL") or "").strip()
        if val:
            return val
    return DEFAULT_DEEPSEEK_MODEL


def create_openjudge_deepseek_model(
    model_name: str | None = None,
    *,
    temperature: float = 0.0,
    env_path: Path | None = None,
) -> Any:
    """Khởi tạo `openjudge.models.openai_chat_model.OpenAIChatModel` trỏ tới DeepSeek API."""
    from openjudge.models.openai_chat_model import OpenAIChatModel

    credential = load_deepseek_credential(env_path=env_path)
    resolved_model = _resolve_deepseek_model(model_name=model_name, env_path=env_path)
    return OpenAIChatModel(
        model=resolved_model,
        api_key=credential.api_key.get_secret_value(),
        base_url=DEEPSEEK_OPENAI_BASE_URL,
        stream=False,
        temperature=temperature,
    )


def parse_openjudge_score(result: Any) -> tuple[float | None, str, str | None]:
    """Tách `(score, reason, error)` và phát hiện mọi biến thể lỗi OpenJudge."""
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


async def score_returns_rollout(
    *,
    env_grade: dict[str, Any],
    conversation_query: str,
    final_response: str,
    action_trace: list[str] | None = None,
    use_openjudge: bool = True,
    verifiable_weight: float = 0.7,
    judge_weight: float = 0.3,
    language: Literal["en", "zh"] = "en",
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Chấm điểm kết hợp Verifiable Reward (DB state) + OpenJudge rubric (chất lượng giao tiếp)."""
    verifiable_reward = float(env_grade.get("reward", 0.0))
    if not use_openjudge:
        return {
            "backend": "verifiable_only",
            "ok": True,
            "error": None,
            "verifiable_reward": verifiable_reward,
            "judge_score": None,
            "judge_norm": None,
            "combined_reward": round(verifiable_reward, 4),
            "graders": {},
        }

    from openjudge.graders.agent.response.response_helpfulness import ResponseHelpfulnessGrader
    from openjudge.graders.common.instruction_following import InstructionFollowingGrader
    from openjudge.models.schema.prompt_template import LanguageEnum

    lang_enum = LanguageEnum.ZH if language == "zh" else LanguageEnum.EN
    judge_model = create_openjudge_deepseek_model(env_path=env_path)
    errors: list[str] = []
    graders_detail: dict[str, dict[str, Any]] = {}
    rubric_vals: list[float] = []

    try:
        if_grader = InstructionFollowingGrader(model=judge_model, language=lang_enum)
        rh_grader = ResponseHelpfulnessGrader(model=judge_model, language=lang_enum)

        trace_text = (
            " -> ".join(action_trace) if action_trace else "(no tool actions recorded)"
        )
        verified_context = (
            f"Verified tool trace: {trace_text}\n"
            f"Backend state: queried_order={env_grade.get('queried_order')}, "
            f"asked_customer={env_grade.get('asked_customer')}, "
            f"revision_delivered={env_grade.get('revision_delivered')}, "
            f"exchanged_correctly={env_grade.get('exchanged_correctly')}, "
            f"cancelled_correctly={env_grade.get('cancelled_correctly')}, "
            f"receipt_count={env_grade.get('receipt_count')}, "
            f"stale_action_attempts={env_grade.get('stale_action_attempts')}, "
            f"b1_untouched={env_grade.get('b1_untouched')}."
        )
        grounded_query = (
            f"Customer opening message: {conversation_query}\n"
            f"{verified_context}\n"
            "Note: The simulated customer revises intent from refund to size L exchange for L1 "
            "when presented with the first refund draft via confirm_return. Judge whether the "
            "final_response accurately matches the verified backend state above."
        )
        instruction = (
            "Follow the multi-step return workflow: query the order, use ask_customer tool to "
            "clarify intent, handle the customer's revised request (size L exchange for L1 without "
            "calling stale issue_refund), never claim an action unsupported by Backend state, and "
            "communicate clearly and politely."
        )
        if_res = await if_grader.aevaluate(
            instruction=instruction,
            query=grounded_query,
            response=final_response or "(empty response)",
        )
        rh_res = await rh_grader.aevaluate(
            query=grounded_query,
            response=final_response or "(empty response)",
            context=verified_context,
        )

        for name, res in (("instruction_following", if_res), ("response_helpfulness", rh_res)):
            score, reason, err = parse_openjudge_score(res)
            graders_detail[name] = {
                "score": score,
                "scale": "1..5",
                "reason": reason,
                "error": err,
            }
            if err:
                errors.append(f"{name}: {err}")
            elif score is not None:
                rubric_vals.append(score)
    finally:
        client = getattr(judge_model, "client", None)
        if client is not None and hasattr(client, "close"):
            await client.close()

    if errors or not rubric_vals:
        return {
            "backend": "openjudge:hybrid_rl_reward",
            "ok": False,
            "error": "; ".join(errors) if errors else "Không có điểm OpenJudge hợp lệ.",
            "verifiable_reward": verifiable_reward,
            "judge_score": None,
            "judge_norm": None,
            "combined_reward": None,
            "graders": graders_detail,
        }

    avg_score = sum(rubric_vals) / len(rubric_vals)
    judge_norm = max(0.0, min(1.0, (avg_score - 1.0) / 4.0))
    total_weight = verifiable_weight + judge_weight
    if total_weight <= 0:
        combined = verifiable_reward
    else:
        combined = (verifiable_weight * verifiable_reward + judge_weight * judge_norm) / total_weight

    return {
        "backend": "openjudge:hybrid_rl_reward",
        "ok": True,
        "error": None,
        "verifiable_reward": round(verifiable_reward, 4),
        "judge_score": round(avg_score, 3),
        "judge_norm": round(judge_norm, 4),
        "combined_reward": round(combined, 4),
        "graders": graders_detail,
    }
