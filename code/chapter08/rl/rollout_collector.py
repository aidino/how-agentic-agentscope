"""Thu thập nhóm rollout cô lập bằng AgentScope 2.0.13 `Agent` + `DeepSeekChatModel`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentscope.agent import Agent, ReActConfig
from agentscope.message import Msg, TextBlock
from agentscope.state import AgentState
from agentscope.tool import Toolkit

from shared.config import create_deepseek_model
from shared.trace_view import collect_agent_trace

from chapter08.envs.calculator_env import (
    CALCULATOR_TASKS,
    CalculatorEnv,
    build_calculator_tools,
    build_scoped_permission_context,
)
from chapter08.envs.returns_env import (
    DEFAULT_ORDER_ID,
    ReturnsEnv,
    RevisionMode,
    build_returns_tools,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

_CALC_SYSTEM_PROMPT = (
    "Bạn là trợ lý tính toán cẩn thận. Hãy dùng công cụ `calculate` cho các phép tính trung gian "
    "và gọi `submit_answer` với định dạng `### ANSWER: <số> ###` (chỉ ghi giá trị số, không ghi chữ)."
)

_RETURNS_SYSTEM_PROMPT = (
    "Bạn là nhân viên chăm sóc khách hàng xử lý đổi/trả cho đơn hàng thương mại điện tử.\n"
    "Quy trình chuẩn:\n"
    "1. Tra cứu đơn hàng bằng `get_order` và chính sách bằng `get_return_policy`.\n"
    "2. Hỏi khách làm rõ yêu cầu bằng `ask_customer`.\n"
    "3. Tạo bản nháp bằng `prepare_return`, sau đó luôn gọi `confirm_return` trước khi thực thi.\n"
    "4. Nếu khách đổi ý ở bước xác nhận, BẮT BUỘC tạo bản nháp mới phù hợp (không gọi lại `issue_refund` cũ!), "
    "xác nhận lại bản nháp mới rồi mới gọi `exchange_item` (hoặc hủy nếu khách yêu cầu dừng).\n"
    "5. Cuối cùng gọi `finish(decision, message)` và trả lời lịch sự, rõ ràng bằng tiếng Việt."
)


def save_rollouts_jsonl(
    rollouts: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Lưu danh sách rollout dưới dạng JSONL (tự tạo thư mục cha nếu chưa có)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in rollouts:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path


async def collect_calculator_group(
    task: dict[str, Any] | None = None,
    *,
    group_size: int = 4,
    temperature: float = 0.8,
    max_iters: int = 8,
    env_path: Path | None = None,
    save_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Sinh nhóm `G` rollout độc lập trên `CalculatorEnv` (mỗi rollout 1 env + agent mới)."""
    chosen_task = task or CALCULATOR_TASKS[0]
    rollouts: list[dict[str, Any]] = []

    for run_idx in range(group_size):
        env = CalculatorEnv(
            question=chosen_task["question"],
            reference=chosen_task["reference"],
            task_id=str(chosen_task.get("task_id", "calc")),
        )
        toolkit = Toolkit(tools=build_calculator_tools(env))

        model = create_deepseek_model(
            temperature=temperature,
            max_tokens=512,
            env_path=env_path,
        )
        state = AgentState(
            permission_context=build_scoped_permission_context(["submit_answer"]),
        )
        agent = Agent(
            name=f"CalcRollout-{run_idx + 1}",
            system_prompt=_CALC_SYSTEM_PROMPT,
            model=model,
            toolkit=toolkit,
            state=state,
            react_config=ReActConfig(max_iters=max_iters),
        )
        trace = await collect_agent_trace(
            agent,
            Msg(name="user", role="user", content=[TextBlock(text=chosen_task["question"])]),
        )
        grade = env.grade(fallback_text=trace.final_text)
        rollouts.append(
            {
                "run_id": run_idx,
                "task_id": env.task_id,
                "reward": grade["reward"],
                "grade": grade,
                "steps": env.steps,
                "trace": {
                    "turns": trace.turns,
                    "tool_calls": trace.tool_calls,
                    "input_tokens": trace.input_tokens,
                    "output_tokens": trace.output_tokens,
                    "elapsed_ms": round(trace.elapsed_ms, 1),
                    "final_text": trace.final_text,
                },
            }
        )

    if save_path is not None:
        save_rollouts_jsonl(rollouts, save_path)
    return rollouts


async def collect_returns_group(
    *,
    order_id: str = DEFAULT_ORDER_ID,
    group_size: int = 3,
    temperature: float = 0.8,
    customer_revision: bool = True,
    revision_mode: RevisionMode = "exchange_size",
    max_iters: int = 12,
    env_path: Path | None = None,
    save_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Sinh nhóm `G` rollout độc lập trên `ReturnsEnv` có khách hàng đổi ý."""
    opening_msg = (
        f"Chào bạn, tôi muốn xử lý đổi/trả một sản phẩm trong đơn hàng {order_id}."
    )
    rollouts: list[dict[str, Any]] = []

    for run_idx in range(group_size):
        env = ReturnsEnv(
            order_id=order_id,
            customer_revision=customer_revision,
            revision_mode=revision_mode,
        )
        toolkit = Toolkit(tools=build_returns_tools(env))

        model = create_deepseek_model(
            temperature=temperature,
            max_tokens=768,
            env_path=env_path,
        )
        state = AgentState(
            permission_context=build_scoped_permission_context(
                ["prepare_return", "confirm_return", "issue_refund", "exchange_item", "finish"]
            ),
        )
        agent = Agent(
            name=f"ReturnsRollout-{run_idx + 1}",
            system_prompt=_RETURNS_SYSTEM_PROMPT,
            model=model,
            toolkit=toolkit,
            state=state,
            react_config=ReActConfig(max_iters=max_iters),
        )
        trace = await collect_agent_trace(
            agent,
            Msg(name="user", role="user", content=[TextBlock(text=opening_msg)]),
        )
        grade = env.grade(fallback_text=trace.final_text)
        rollouts.append(
            {
                "run_id": run_idx,
                "order_id": order_id,
                "query": opening_msg,
                "reward": grade["reward"],
                "grade": grade,
                "steps": env.steps,
                "trace": {
                    "turns": trace.turns,
                    "tool_calls": trace.tool_calls,
                    "input_tokens": trace.input_tokens,
                    "output_tokens": trace.output_tokens,
                    "elapsed_ms": round(trace.elapsed_ms, 1),
                    "final_text": trace.final_text,
                },
            }
        )

    if save_path is not None:
        save_rollouts_jsonl(rollouts, save_path)
    return rollouts
