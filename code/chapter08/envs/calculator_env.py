"""Môi trường CalculatorEnv nhiều bước với bộ đánh giá AST an toàn và Verifiable Reward.

Lấy cảm hứng từ thí nghiệm 8-1 (*Calculator Tool Use & GRPO*) của `how-agentic`:
- Model nhận bài toán nhiều bước + tool `calculate(expression)` + tool `submit_answer(answer)`.
- Đáp án tham chiếu CHỈ lưu trong môi trường để `grade()` chấm độc lập, không đưa vào context.
- Thưởng xác định (Verifiable Reward): `1.0` nếu đáp án nằm trong sai số `rel_tol=1e-4`
  (`abs_tol=1.0` cho làm tròn VND), model đã gọi `calculate` ít nhất `min_tool_calls` lần,
  VÀ đúng định dạng `### ANSWER: <số> ###` (khi `require_format=True`); ngược lại `0.0`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
from typing import Any, Callable

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionRule,
)
from agentscope.tool import FunctionTool, ToolBase, ToolChunk

_ANSWER_TAG_RE = re.compile(r"###\s*ANSWER\s*:\s*([^#\n]+?)\s*###", re.IGNORECASE)
_VI_THOUSANDS_RE = re.compile(r"^[-+]?[1-9]\d{0,2}(?:\.\d{3})+$")
_NUMBER_RE = re.compile(
    r"[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|[1-9]\d{0,2}(?:\.\d{3})+(?!\d|\.\d)|\d+(?:\.\d+)?)"
)

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
}

# Bộ bài toán mẫu (nhiều bước tính toán dễ mắc bẫy thứ tự giảm giá / thuế / phí ship).
CALCULATOR_TASKS: list[dict[str, Any]] = [
    {
        "task_id": "discount_shipping_tax",
        "question": (
            "Một đơn hàng gồm 3 quyển sách (168000đ/quyển) được giảm giá 15% chỉ trên tiền hàng; "
            "phí vận chuyển 32000đ KHÔNG được giảm giá và KHÔNG chịu thuế. "
            "Sau đó cộng thuế VAT 8% trên tiền hàng sau giảm. "
            "Hãy dùng công cụ `calculate` để tính từng bước và nộp tổng thanh toán cuối cùng "
            "(đơn vị đồng) qua `submit_answer` theo định dạng `### ANSWER: <số> ###`."
        ),
        "reference": 494672.0,  # 3*168000=504000; *0.85=428400; *1.08=462672; +32000=494672
    },
    {
        "task_id": "coupon_cap_split",
        "question": (
            "Hai sản phẩm giá 450000đ và 320000đ được áp mã giảm 20% nhưng mức giảm tối đa 140000đ, "
            "rồi cộng phí gói quà 25000đ và chia đều cho 3 người. "
            "Dùng công cụ `calculate` và nộp số tiền mỗi người phải trả qua `submit_answer` "
            "theo định dạng `### ANSWER: <số> ###`."
        ),
        "reference": 218333.33333333334,  # (770000 - 140000 + 25000) / 3
    },
]


def _safe_eval_node(node: ast.AST) -> int | float:
    """Đệ quy tính biểu thức toán học từ AST (từ chối tuyệt đối import, attribute, lambda)."""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Số mũ vượt giới hạn an toàn (|exp| <= 100).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Không thể chia cho 0.")
        result = _BIN_OPS[type(node.op)](left, right)
        if not math.isfinite(result):
            raise ValueError("Kết quả không hữu hạn.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise ValueError("Không hỗ trợ keyword args trong hàm toán học.")
        args = [_safe_eval_node(arg) for arg in node.args]
        result = _SAFE_FUNCS[node.func.id](*args)
        if not math.isfinite(result):
            raise ValueError("Kết quả không hữu hạn.")
        return result
    raise ValueError(f"Cú pháp không được phép: {type(node).__name__}")


def extract_numeric_answer(text: str) -> tuple[float | None, bool]:
    """Tách giá trị số và kiểm tra định dạng `### ANSWER: <val> ###`.

    Returns:
        `(value, format_ok)` — `format_ok=True` nếu tìm thấy thẻ chuẩn `### ANSWER: ... ###`.
    """
    raw = str(text or "").strip()
    if not raw:
        return None, False

    tag_match = _ANSWER_TAG_RE.search(raw)
    format_ok = tag_match is not None
    candidate = tag_match.group(1).strip() if tag_match else raw

    # Làm sạch ký hiệu tiền tệ phổ biến nhưng giữ dấu âm/dấu chấm thập phân.
    cleaned = (
        candidate.replace("VND", "")
        .replace("vnd", "")
        .replace("đ", "")
        .replace("Đ", "")
    )
    if format_ok:
        cleaned = cleaned.replace(" ", "")

    matches = _NUMBER_RE.findall(cleaned)
    if not matches:
        return None, format_ok
    # Khi không có thẻ chuẩn, lấy số cuối cùng (tránh dính số đếm đầu câu như "3 quyển sách...").
    raw_num = matches[0] if format_ok else matches[-1]
    if _VI_THOUSANDS_RE.fullmatch(raw_num):
        num_str = raw_num.replace(".", "")
    else:
        num_str = raw_num.replace(",", "")
    try:
        return float(num_str), format_ok
    except ValueError:
        return None, format_ok


def build_scoped_permission_context(
    allowed_tools: list[str] | None = None,
) -> PermissionContext:
    """Tạo `PermissionContext(mode=DEFAULT)` với `allow_rules` tường minh theo từng tool."""
    allow_rules: dict[str, list[PermissionRule]] = {}
    for tool_name in allowed_tools or []:
        allow_rules[tool_name] = [
            PermissionRule(
                tool_name=tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="session",
            )
        ]
    return PermissionContext(
        mode=PermissionMode.DEFAULT,
        allow_rules=allow_rules,
    )


def _json_tool_chunk(payload: dict[str, Any]) -> ToolChunk:
    ok = bool(payload.get("ok", False))
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.SUCCESS if ok else ToolResultState.ERROR,
        is_last=True,
    )


class CalculatorEnv:
    """Môi trường giải toán nhiều bước có tool `calculate` & `submit_answer` và reward xác định."""

    def __init__(
        self,
        question: str,
        reference: float,
        *,
        task_id: str = "custom",
        rel_tol: float = 1e-4,
        abs_tol: float = 1.0,
        min_tool_calls: int = 1,
        require_format: bool = True,
    ) -> None:
        self.task_id = task_id
        self.question = question
        self._reference = float(reference)  # Ẩn khỏi visible_state_dict()
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol
        self.min_tool_calls = min_tool_calls
        self.require_format = require_format

        self.tool_calls: int = 0
        self.history: list[dict[str, Any]] = []
        self.submitted_raw: str | None = None
        self.steps: list[dict[str, Any]] = []

    def visible_state_dict(self) -> dict[str, Any]:
        """Trạng thái chỉ gồm phần model được phép nhìn thấy (không lộ đáp án tham chiếu)."""
        return {
            "task_id": self.task_id,
            "calc_count": self.tool_calls,
            "last_value": self.history[-1]["value"] if self.history else None,
            "submitted": self.submitted_raw is not None,
        }

    def visible_state_key(self) -> str:
        """Khóa băm chuẩn hóa cho anchor state (tương thích GiGPO `env_state_hash`)."""
        canonical = json.dumps(self.visible_state_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def calculate(self, expression: str) -> dict[str, Any]:
        """Thực thi biểu thức số học an toàn bằng AST."""
        anchor = self.visible_state_key()
        expr = str(expression or "").strip()
        try:
            tree = ast.parse(expr, mode="eval")
            value = _safe_eval_node(tree)
            payload: dict[str, Any] = {
                "ok": True,
                "expression": expr,
                "value": round(float(value), 6),
            }
            self.tool_calls += 1
            self.history.append(payload)
            step_reward = 0.0
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError) as exc:
            payload = {"ok": False, "expression": expr, "error": str(exc)}
            step_reward = -0.05

        self.steps.append(
            {
                "anchor_state": anchor,
                "action": f"calculate({expr})",
                "tool": "calculate",
                "ok": payload["ok"],
                "step_reward": step_reward,
            }
        )
        return payload

    def submit_answer(self, answer: str) -> dict[str, Any]:
        """Ghi nhận đáp án cuối do model nộp (đánh giá thực hiện riêng ở `grade()`)."""
        anchor = self.visible_state_key()
        self.submitted_raw = str(answer or "").strip()
        parsed, format_ok = extract_numeric_answer(self.submitted_raw)
        payload = {
            "ok": True,
            "submitted": self.submitted_raw,
            "parsed_value": parsed,
            "format_ok": format_ok,
        }
        self.steps.append(
            {
                "anchor_state": anchor,
                "action": f"submit_answer({self.submitted_raw})",
                "tool": "submit_answer",
                "ok": True,
                "step_reward": 0.0,
            }
        )
        return payload

    def grade(
        self,
        fallback_text: str = "",
        *,
        require_format: bool | None = None,
    ) -> dict[str, Any]:
        """Chấm Verifiable Reward độc lập dựa trên đáp án tham chiếu, tool call và định dạng."""
        source_text = self.submitted_raw if self.submitted_raw is not None else fallback_text
        extracted, format_ok = extract_numeric_answer(source_text)
        used_calculator = self.tool_calls >= self.min_tool_calls
        enforce_format = self.require_format if require_format is None else require_format
        format_passed = format_ok if enforce_format else True

        correct_value = False
        if extracted is not None:
            if math.isclose(self._reference, 0.0, abs_tol=self.abs_tol):
                correct_value = math.isclose(extracted, 0.0, abs_tol=self.abs_tol)
            else:
                correct_value = math.isclose(
                    extracted, self._reference, rel_tol=self.rel_tol, abs_tol=self.abs_tol
                )

        reward = 1.0 if (correct_value and used_calculator and format_passed) else 0.0
        return {
            "task_id": self.task_id,
            "reward": reward,
            "correct_value": correct_value,
            "used_calculator": used_calculator,
            "format_ok": format_ok,
            "require_format": enforce_format,
            "tool_calls": self.tool_calls,
            "extracted_answer": extracted,
            "reference": self._reference,
        }


def build_calculator_tools(env: CalculatorEnv) -> list[ToolBase]:
    """Đóng gói `calculate` (read-only) và `submit_answer` (mutating) thành `FunctionTool`."""

    async def calculate(expression: str) -> ToolChunk:
        """Tính giá trị biểu thức số học an toàn (+, -, *, /, //, %, **, abs, round).

        Args:
            expression: Biểu thức toán học hợp lệ, ví dụ `(3 * 168000) * 0.85`.
        """
        return _json_tool_chunk(env.calculate(expression))

    async def submit_answer(answer: str) -> ToolChunk:
        """Nộp đáp án cuối cùng theo định dạng `### ANSWER: <số> ###`.

        Args:
            answer: Chuỗi chứa đáp án cuối cùng.
        """
        return _json_tool_chunk(env.submit_answer(answer))

    return [
        FunctionTool(calculate, is_read_only=True, is_concurrency_safe=False),
        FunctionTool(submit_answer, is_read_only=False, is_concurrency_safe=False),
    ]
