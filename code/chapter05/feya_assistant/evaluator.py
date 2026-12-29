"""Đánh giá chất lượng ký ức bằng chỉ số xác định (offline) và OpenJudge (`py-openjudge==0.2.5`)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from shared.config import DEFAULT_DEEPSEEK_MODEL, load_deepseek_credential, read_env_value

DEEPSEEK_OPENAI_BASE_URL = "https://api.deepseek.com"
_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def _normalize_tokens(text: str) -> list[str]:
    """Tách token chữ thường giữ nguyên dấu tiếng Việt (tránh phụ thuộc `jieba` gây SyntaxWarning)."""
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


def compute_token_f1(expected: str, predicted: str) -> float:
    """Tính Token F1 chuẩn giữa câu trả lời kỳ vọng và câu trả lời dự đoán."""
    gold = _normalize_tokens(expected)
    pred = _normalize_tokens(predicted)
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0

    overlap = sum((Counter(gold) & Counter(pred)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return (2.0 * precision * recall) / (precision + recall)


def compute_evidence_recall(
    required_turn_ids: list[str] | set[str],
    retrieved_turn_ids: list[str] | set[str],
) -> float:
    """Tính độ bao phủ bằng chứng R_e = |E ∩ S| / |E| (theo how-agentic Mục 5.5.3)."""
    req = set(required_turn_ids)
    if not req:
        return 1.0
    hit = req & set(retrieved_turn_ids)
    return len(hit) / len(req)


def create_openjudge_deepseek_model(
    model_name: str | None = None,
    *,
    temperature: float = 0.0,
    env_path: Path | None = None,
) -> Any:
    """Khởi tạo `openjudge.models.openai_chat_model.OpenAIChatModel` trỏ tới DeepSeek API."""
    from openjudge.models.openai_chat_model import OpenAIChatModel

    credential = load_deepseek_credential(env_path=env_path)
    resolved_model = (
        model_name
        or read_env_value("DEEPSEEK_MODEL", env_path=env_path)
        or DEFAULT_DEEPSEEK_MODEL
    )
    return OpenAIChatModel(
        model=resolved_model,
        api_key=credential.api_key.get_secret_value(),
        base_url=DEEPSEEK_OPENAI_BASE_URL,
        stream=False,
        temperature=temperature,
    )


async def evaluate_memory_recall(
    question: str,
    expected: str,
    predicted: str,
    *,
    context: str = "",
    use_openjudge: bool = True,
    language: Literal["en", "zh"] = "en",
    threshold: float = 3.0,
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Chấm điểm một câu trả lời hồi tưởng ký ức bằng OpenJudge hoặc Token F1 offline.

    Args:
        question: Câu hỏi kiểm tra ký ức.
        expected: Đáp án chuẩn dùng riêng cho khâu chấm điểm (không lọt vào bước truy hồi).
        predicted: Câu trả lời thật của trợ lý Feya.
        context: Ngữ cảnh bổ sung (mốc thời gian, scope) cho giám khảo LLM.
        use_openjudge: Nếu `True`, dùng `CorrectnessGrader` của `py-openjudge` với DeepSeek;
            nếu `False`, chỉ tính `token_f1` hoàn toàn offline.
        language: Ngôn ngữ prompt nội bộ của OpenJudge (`"en"` hoặc `"zh"`).
        threshold: Ngưỡng đạt của `CorrectnessGrader` (thang 1..5, mặc định 3.0).
    """
    token_f1 = compute_token_f1(expected, predicted)
    exact_match = (
        " ".join(_normalize_tokens(expected)) == " ".join(_normalize_tokens(predicted))
    )

    if not use_openjudge:
        return {
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "backend": "offline:token_f1",
            "ok": True,
            "error": None,
            "score": round(token_f1, 4),
            "normalized_score": round(token_f1, 4),
            "passed": token_f1 >= 0.5,
            "reason": f"Chấm offline bằng Token F1 ({token_f1:.3f}).",
            "token_f1": round(token_f1, 4),
            "exact_match": exact_match,
            "metadata": {},
        }

    from openjudge.graders.common.correctness import CorrectnessGrader
    from openjudge.models.schema.prompt_template import LanguageEnum

    lang_enum = LanguageEnum.ZH if language == "zh" else LanguageEnum.EN
    judge_model = create_openjudge_deepseek_model(env_path=env_path)
    grader = CorrectnessGrader(
        model=judge_model,
        threshold=threshold,
        language=lang_enum,
    )
    result = await grader.aevaluate(
        query=question,
        response=predicted,
        reference_response=expected,
        context=context,
    )

    raw_score, reason, err_text = _parse_grader_result(result)
    if err_text is not None or raw_score is None:
        err_msg = err_text or reason or "Unknown OpenJudge error"
        return {
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "backend": "openjudge:CorrectnessGrader",
            "ok": False,
            "error": err_msg,
            "score": None,
            "normalized_score": None,
            "passed": False,
            "reason": reason if reason.startswith("Evaluation error:") else f"Lỗi OpenJudge: {err_msg}",
            "token_f1": round(token_f1, 4),
            "exact_match": exact_match,
            "metadata": {"error": err_msg},
        }

    normalized = max(0.0, min(1.0, (raw_score - 1.0) / 4.0))
    return {
        "question": question,
        "expected": expected,
        "predicted": predicted,
        "backend": "openjudge:CorrectnessGrader",
        "ok": True,
        "error": None,
        "score": raw_score,
        "normalized_score": round(normalized, 4),
        "passed": raw_score >= threshold,
        "reason": reason,
        "token_f1": round(token_f1, 4),
        "exact_match": exact_match,
        "metadata": dict(getattr(result, "metadata", {}) or {}),
    }


def _parse_grader_result(res: Any) -> tuple[float | None, str, str | None]:
    """Phát hiện lỗi OpenJudge kể cả khi grader bắt ngoại lệ và trả `score=0.0, reason="Evaluation error: ..."`."""
    reason = str(getattr(res, "reason", "") or "")
    raw_error = getattr(res, "error", None)
    if raw_error:
        err_text = str(raw_error)
        return None, reason or f"Evaluation error: {err_text}", err_text
    if type(res).__name__ == "GraderError":
        err_text = reason or "OpenJudge returned GraderError"
        return None, err_text, err_text
    if reason.startswith("Evaluation error:"):
        return None, reason, reason
    return float(getattr(res, "score", 0.0)), reason, None


def _parse_binary_memory_result(res: Any) -> tuple[float | None, str, str | None]:
    return _parse_grader_result(res)


async def evaluate_memory_write(
    observation: str,
    memory_text: str,
    *,
    context: str = "",
    use_openjudge: bool = True,
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Đánh giá chất lượng ghi/nén ký ức bằng 2 grader chuyên biệt của OpenJudge:
    `MemoryAccuracyGrader` và `MemoryDetailPreservationGrader` (thang nhị phân 0.0 / 1.0).

    Khi grader gặp lỗi API/parse, trường `ok=False`, điểm tương ứng là `None` và `error`
    chứa thông điệp gốc thay vì âm thầm coi lỗi là `0.0`.
    """
    token_f1 = compute_token_f1(observation, memory_text)
    if not use_openjudge:
        return {
            "backend": "offline:token_f1",
            "ok": True,
            "error": None,
            "accuracy_score": 1.0 if token_f1 >= 0.4 else 0.0,
            "accuracy_reason": f"Ước lượng offline bằng Token F1 ({token_f1:.3f}).",
            "detail_score": 1.0 if token_f1 >= 0.5 else 0.0,
            "detail_reason": f"Ước lượng offline bằng Token F1 ({token_f1:.3f}).",
            "token_f1": round(token_f1, 4),
        }

    from openjudge.graders.agent.memory.memory_accuracy import MemoryAccuracyGrader
    from openjudge.graders.agent.memory.memory_detail_preservation import (
        MemoryDetailPreservationGrader,
    )

    judge_model = create_openjudge_deepseek_model(env_path=env_path)
    acc_grader = MemoryAccuracyGrader(model=judge_model)
    det_grader = MemoryDetailPreservationGrader(model=judge_model)

    acc_res = await acc_grader.aevaluate(
        observation=observation,
        memory=memory_text,
        context=context,
    )
    det_res = await det_grader.aevaluate(
        observation=observation,
        memory=memory_text,
        context=context,
    )
    acc_score, acc_reason, acc_err = _parse_binary_memory_result(acc_res)
    det_score, det_reason, det_err = _parse_binary_memory_result(det_res)
    errors = [e for e in (acc_err, det_err) if e]
    return {
        "backend": "openjudge:memory_graders",
        "ok": not errors,
        "error": "; ".join(errors) if errors else None,
        "accuracy_score": acc_score,
        "accuracy_reason": acc_reason,
        "detail_score": det_score,
        "detail_reason": det_reason,
        "token_f1": round(token_f1, 4),
    }
