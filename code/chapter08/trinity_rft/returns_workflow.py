"""Mẫu `ReturnsGiGPOWorkflow` bám sát hợp đồng `Workflow` của `Trinity-RFT==0.6.0`.

Khi chạy thật trên GPU cluster có cài `trinity-rft==0.6.0`, lớp kế thừa trực tiếp
`trinity.common.workflows.workflow.MultiTurnWorkflow` và xuất danh sách `Experience` kèm:
- `eid.run` và `eid.step`
- `info["env_state_hash"]` = `ReturnsEnv.visible_state_key()` (anchor state cho GiGPO)
- `info["step_reward"]` = phần thưởng/phạt tức thời tại từng bước (tránh fallback sparse)
- `reward` = phần thưởng cuối của toàn quỹ đạo (Verifiable DB state + tùy chọn OpenJudge)

Trên máy CPU không cài `trinity-rft`, module vẫn nạp sạch nhờ lớp nền nhẹ `_WorkflowStub`
để minh họa rõ hợp đồng dữ liệu và kiểm thử định dạng step-level metadata offline.
"""

from __future__ import annotations

from typing import Any, List, Optional

from chapter08.envs.returns_env import DEFAULT_ORDER_ID, ReturnsEnv, RevisionMode

try:  # pragma: no cover - chỉ kích hoạt trên GPU cluster có cài trinity-rft==0.6.0
    from trinity.common.workflows.workflow import MultiTurnWorkflow as _BaseWorkflow
except ImportError:
    class _BaseWorkflow:  # type: ignore[no-redef]
        """Giao diện tối giản tương thích chữ ký `Trinity-RFT v0.6.0` cho môi trường CPU."""

        can_reset: bool = False
        can_repeat: bool = False
        is_async: bool = False

        def __init__(
            self,
            *,
            task: Any,
            model: Any,
            auxiliary_models: Optional[List[Any]] = None,
        ) -> None:
            self.task = task
            self.model = model
            self.auxiliary_model_wrappers = auxiliary_models
            self.run_id_base = 0
            self.repeat_times = 1

        def set_repeat_times(self, repeat_times: int, run_id_base: int) -> None:
            self.repeat_times = repeat_times
            self.run_id_base = run_id_base


def build_gigpo_step_records(
    env: ReturnsEnv,
    *,
    run_id: int,
    episode_reward: float,
) -> list[dict[str, Any]]:
    """Chuyển trace của `ReturnsEnv` sang bản ghi bước khớp hợp đồng `GiGPOAdvantageFn`.

    Cộng `episode_reward` vào `info["step_reward"]` của bước cuối để `GiGPOAdvantageFn`
    không làm triệt tiêu `G_t` về `0.0` cho các quỹ đạo thắng (do Trinity-RFT chỉ fallback
    về `exp.reward` khi khóa `step_reward` hoàn toàn vắng mặt).
    """
    records: list[dict[str, Any]] = []
    last_idx = len(env.steps) - 1
    for step_idx, step in enumerate(env.steps):
        step_reward = float(step["step_reward"])
        if step_idx == last_idx:
            step_reward += float(episode_reward)
        records.append(
            {
                "eid": {"run": run_id, "step": step_idx},
                "reward": float(episode_reward),
                "action": step["action"],
                "info": {
                    "env_state_hash": step["anchor_state"],
                    "step_reward": step_reward,
                    "tool": step["tool"],
                    "ok": bool(step["ok"]),
                },
            }
        )
    return records


class ReturnsGiGPOWorkflow(_BaseWorkflow):
    """Workflow đa lượt cho bài toán đổi trả có khách đổi ý, tương thích `GiGPOAdvantageFn`."""

    can_reset: bool = True
    can_repeat: bool = True
    is_async: bool = False

    def __init__(
        self,
        *,
        task: Any,
        model: Any,
        auxiliary_models: Optional[List[Any]] = None,
    ) -> None:
        super().__init__(task=task, model=model, auxiliary_models=auxiliary_models)
        self.reset(task)

    def reset(self, task: Any) -> None:
        self.task = task
        raw = getattr(task, "raw_task", None) or {}
        wf_args = getattr(task, "workflow_args", None) or {}
        self.order_id = str(raw.get("order_id", DEFAULT_ORDER_ID))
        self.customer_revision = bool(wf_args.get("customer_revision", True))
        self.revision_mode: RevisionMode = wf_args.get("revision_mode", "exchange_size")
        self.max_env_steps = int(wf_args.get("max_env_steps", 12))

    def _new_env(self) -> ReturnsEnv:
        return ReturnsEnv(
            order_id=self.order_id,
            customer_revision=self.customer_revision,
            revision_mode=self.revision_mode,
        )

    def run(self) -> list[Any]:
        """Template tham chiếu cho GPU cluster (không gọi LLM thật trong chế độ CPU cục bộ).

        Chạy `self.repeat_times` quỹ đạo cô lập và gắn `env_state_hash` + `step_reward`.
        Trên máy CPU cục bộ không có `trinity-rft` / vLLM, vòng lặp này chỉ khởi tạo môi trường
        rỗng để kiểm chứng hợp đồng dữ liệu bước mà không phát sinh gọi LLM. Khi triển khai thật
        trên GPU cluster với `trinity-rft==0.6.0`, thay phần `env` loop này bằng vòng lặp gọi
        `self.model.chat(messages, **rollout_args)` và
        `self.process_messages_to_experience(messages, reward, info=...)` để giữ `tokens`,
        `action_mask`, và `logprobs` phục vụ bước Trainer tính PPO ratio.
        """
        experiences: list[Any] = []
        for offset in range(self.repeat_times):
            env = self._new_env()
            run_id = self.run_id_base + offset
            grade = env.grade()
            experiences.extend(
                build_gigpo_step_records(env, run_id=run_id, episode_reward=grade["reward"])
            )
        return experiences
