"""Đánh giá chất lượng ký ức bằng chỉ số xác định (offline) và OpenJudge (`py-openjudge==0.2.5`)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from shared.config import DEFAULT_DEEPSEEK_MODEL, _read_env_value, load_deepseek_credential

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
        or _read_env_value("DEEPSEEK_MODEL", env_path=env_path)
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

    error = getattr(result, "error", None)
    if error:
        return {
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "backend": "openjudge:CorrectnessGrader",
            "score": 0.0,
            "normalized_score": 0.0,
            "passed": False,
            "reason": f"Lỗi OpenJudge: {error}",
            "token_f1": round(token_f1, 4),
            "exact_match": exact_match,
            "metadata": {"error": str(error)},
        }

    raw_score = float(getattr(result, "score", 0.0))
    normalized = max(0.0, min(1.0, (raw_score - 1.0) / 4.0))
    return {
        "question": question,
        "expected": expected,
        "predicted": predicted,
        "backend": "openjudge:CorrectnessGrader",
        "score": raw_score,
        "normalized_score": round(normalized, 4),
        "passed": raw_score >= threshold,
        "reason": str(getattr(result, "reason", "")),
        "token_f1": round(token_f1, 4),
        "exact_match": exact_match,
        "metadata": dict(getattr(result, "metadata", {}) or {}),
    }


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
    """
    token_f1 = compute_token_f1(observation, memory_text)
    if not use_openjudge:
        return {
            "backend": "offline:token_f1",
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
    return {
        "backend": "openjudge:memory_graders",
        "accuracy_score": float(getattr(acc_res, "score", 0.0)),
        "accuracy_reason": str(getattr(acc_res, "reason", "")),
        "detail_score": float(getattr(det_res, "score", 0.0)),
        "detail_reason": str(getattr(det_res, "reason", "")),
        "token_f1": round(token_f1, 4),
    }
