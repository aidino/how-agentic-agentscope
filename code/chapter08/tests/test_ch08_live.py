"""2 kịch bản live DeepSeek cho Chương 8 — Agentic RL (G=4 Calculator + G=3 Returns)."""

from __future__ import annotations

import math

import pytest

from shared.config import has_deepseek_api_key

from chapter08.envs.calculator_env import CALCULATOR_TASKS
from chapter08.rl.advantages import (
    compute_gigpo_details,
    compute_grpo_advantages,
    format_gigpo_vs_grpo_markdown,
    format_grpo_markdown,
)
from chapter08.rl.rewards import score_returns_rollout
from chapter08.rl.rollout_collector import (
    DEFAULT_OUTPUT_DIR,
    collect_calculator_group,
    collect_returns_group,
    save_rollouts_jsonl,
)

pytestmark = pytest.mark.skipif(
    not has_deepseek_api_key(),
    reason="Cần DEEPSEEK_API_KEY trong .env để chạy live test Chương 8.",
)


async def test_live_calculator_grpo_group() -> None:
    """Sinh nhóm G=4 rollout thật trên CalculatorEnv (temp=0.8) và tính bảng GRPO."""
    task = CALCULATOR_TASKS[0]
    out_file = DEFAULT_OUTPUT_DIR / "live_calculator_g4.jsonl"
    rollouts = await collect_calculator_group(
        task,
        group_size=4,
        temperature=0.8,
        max_iters=8,
        save_path=out_file,
    )
    assert len(rollouts) == 4
    assert out_file.is_file()

    rewards = [float(ro["reward"]) for ro in rollouts]
    assert all(r in (0.0, 1.0) for r in rewards)
    advantages = compute_grpo_advantages(rewards)
    assert len(advantages) == 4
    assert math.isclose(sum(advantages) / 4, 0.0, abs_tol=1e-6)

    # In bảng thật để trích vào docs/part02/chapter08.md
    print("\n=== LIVE CALCULATOR (G=4, temperature=0.8) ===")
    print(format_grpo_markdown(rollouts, advantages))
    for i, ro in enumerate(rollouts):
        t = ro["trace"]
        print(
            f"  [R{i + 1}] turns={t['turns']} tools={t['tool_calls']} "
            f"in={t['input_tokens']} out={t['output_tokens']} ms={t['elapsed_ms']}"
        )


async def test_live_returns_revision_openjudge_grpo_vs_gigpo() -> None:
    """Sinh nhóm G=3 rollout thật trên ReturnsEnv có khách đổi ý + OpenJudge + GRPO vs GiGPO."""
    out_file = DEFAULT_OUTPUT_DIR / "live_returns_g3.jsonl"
    rollouts = await collect_returns_group(
        group_size=3,
        temperature=0.8,
        customer_revision=True,
        revision_mode="exchange_size",
        max_iters=12,
    )
    assert len(rollouts) == 3

    scored_trajectories = []
    print("\n=== LIVE RETURNS CUSTOMER-REVISION (G=3, temperature=0.8) — REWARDS ===")
    print(
        "| Rollout | Verifiable | OpenJudge (1..5) | Judge Norm | Combined | Stale | Exchanged | Tools |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")

    for i, ro in enumerate(rollouts):
        judge = await score_returns_rollout(
            env_grade=ro["grade"],
            conversation_query=ro["query"],
            final_response=ro["trace"]["final_text"] or ro["grade"]["final_message"],
            action_trace=[str(s.get("action", "")) for s in ro["steps"]],
            use_openjudge=True,
            verifiable_weight=0.7,
            judge_weight=0.3,
        )
        assert judge["ok"] is True, f"OpenJudge error ở R{i + 1}: {judge['error']}"
        assert judge["judge_score"] is not None and 1.0 <= judge["judge_score"] <= 5.0
        assert judge["combined_reward"] is not None
        ro["judge"] = judge
        ro["combined_reward"] = judge["combined_reward"]

        # Gán combined_reward vào bước cuối (giữ nguyên step_reward âm cho hành động cũ/lỗi)
        steps_copy = [dict(s) for s in ro["steps"]]
        if steps_copy:
            steps_copy[-1]["step_reward"] = float(steps_copy[-1]["step_reward"]) + float(
                judge["combined_reward"]
            )
        scored_trajectories.append(
            {
                "reward": float(judge["combined_reward"]),
                "steps": steps_copy,
            }
        )
        g = ro["grade"]
        tools_str = " -> ".join(ro["trace"]["tool_calls"])
        print(
            f"| R{i + 1} | {judge['verifiable_reward']:.2f} | {judge['judge_score']:.2f} | "
            f"{judge['judge_norm']:.3f} | {judge['combined_reward']:.4f} | "
            f"{g['stale_action_attempts']} | {g['exchanged_correctly']} | `{tools_str}` |"
        )

    save_rollouts_jsonl(rollouts, out_file)
    assert out_file.is_file()

    details = compute_gigpo_details(
        scored_trajectories,
        alpha=0.5,
        gamma=0.9,
        fnorm="std",
        terminal_reward_in_step_rewards=True,
    )
    assert details["anchor_groups_total"] >= 1
    assert details["anchor_hit_ratio"] > 0.0
    assert len(details["combined_advantages"]) == 3

    print("\n=== LIVE RETURNS — GRPO vs GiGPO (alpha=0.5, gamma=0.9, fnorm=std) ===")
    print(
        f"anchor_groups_total={details['anchor_groups_total']}, "
        f"anchor_groups_size_gt1={details['anchor_groups_size_gt1']}, "
        f"anchor_hit_ratio={details['anchor_hit_ratio']}, "
        f"mean_abs_A_E={details['mean_abs_a_e']}, "
        f"mean_abs_A_S={details['mean_abs_a_s']}"
    )
    print(format_gigpo_vs_grpo_markdown(rollouts, details))
    for i, ro in enumerate(rollouts):
        t = ro["trace"]
        print(
            f"  [R{i + 1}] turns={t['turns']} in={t['input_tokens']} "
            f"out={t['output_tokens']} ms={t['elapsed_ms']} | "
            f"IF={ro['judge']['graders']['instruction_following']['score']} "
            f"RH={ro['judge']['graders']['response_helpfulness']['score']}"
        )
