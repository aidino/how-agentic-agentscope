"""Thành phần RL cho Chương 8: Rewards (Verifiable + OpenJudge), GRPO/GiGPO Advantages, Rollout Collector."""

from chapter08.rl.advantages import (
    compute_discounted_returns,
    compute_gigpo_advantages,
    compute_gigpo_details,
    compute_grpo_advantages,
    format_gigpo_vs_grpo_markdown,
    format_grpo_markdown,
)
from chapter08.rl.rewards import (
    create_openjudge_deepseek_model,
    parse_openjudge_score,
    score_returns_rollout,
)
from chapter08.rl.rollout_collector import (
    DEFAULT_OUTPUT_DIR,
    collect_calculator_group,
    collect_returns_group,
    save_rollouts_jsonl,
)

__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "collect_calculator_group",
    "collect_returns_group",
    "compute_discounted_returns",
    "compute_gigpo_advantages",
    "compute_gigpo_details",
    "compute_grpo_advantages",
    "create_openjudge_deepseek_model",
    "format_gigpo_vs_grpo_markdown",
    "format_grpo_markdown",
    "parse_openjudge_score",
    "save_rollouts_jsonl",
    "score_returns_rollout",
]
