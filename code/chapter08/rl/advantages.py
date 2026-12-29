"""Tính toán Advantage cho GRPO (episode-level) và GiGPO (episode + anchor step-level).

Đối chiếu trực tiếp công thức với:
- `how-agentic` Chương 8 (§8.2.3 & §8.4.3)
- `agentscope-ai/Trinity-RFT` v0.6.0 (`trinity/algorithm/advantage_fn/gigpo_advantage.py`)

Quy ước ánh xạ tham số:
- `alpha` trong `compute_gigpo_advantages()` tương ứng trực tiếp với `omega` trong Trinity-RFT v0.6.0:
  `A_{i,t} = A_E[i] + alpha * A_S[i, t]`.
- `compute_grpo_advantages()` dùng độ lệch chuẩn tổng thể (`ddof=0`) để vector có trung bình đúng `0.0`
  và độ lệch chuẩn đúng `1.0` trên nhóm nhỏ (ví dụ `[0, 1, 1, 0] -> [-1, +1, +1, -1]`).
  Lưu ý: PyTorch `torch.std` mặc định dùng `ddof=1` (Bessel's correction) nên độ lớn tuyệt đối
  hơi khác, nhưng thứ tự và dấu advantage hoàn toàn nhất quán.
"""

from __future__ import annotations

import math
from typing import Any, Literal


def _group_normalize(
    values: list[float],
    *,
    fnorm: Literal["std", "none"] = "std",
    eps: float = 1e-8,
) -> list[float]:
    """Chuẩn hóa một nhóm scalar rewards theo GRPO (`fnorm='std'`) hoặc RLOO (`fnorm='none'`)."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.0]

    mean = sum(values) / n
    if fnorm == "none":
        return [v - mean for v in values]

    variance = sum((v - mean) ** 2 for v in values) / n
    std = math.sqrt(variance)
    if std <= eps:
        return [0.0] * n
    return [(v - mean) / (std + eps) for v in values]


def compute_grpo_advantages(
    group_rewards: list[float],
    eps: float = 1e-8,
) -> list[float]:
    """Tính Group Relative Advantage (GRPO) cho một nhóm `G` quỹ đạo cùng bài toán.

    Công thức: `A_i = (R_i - mean(R)) / (std(R) + eps)`.
    Nếu tất cả reward bằng nhau (`std <= eps`), trả toàn `0.0` (không chia cho 0).
    """
    return _group_normalize([float(r) for r in group_rewards], fnorm="std", eps=eps)


def compute_discounted_returns(
    step_rewards: list[float],
    *,
    gamma: float = 0.9,
) -> list[float]:
    """Tính discounted return ngược từ cuối quỹ đạo: `G_t = sum_{k>=t} gamma^{k-t} r_k`."""
    n = len(step_rewards)
    if n == 0:
        return []
    returns = [0.0] * n
    running = 0.0
    for t in range(n - 1, -1, -1):
        running = float(step_rewards[t]) + gamma * running
        returns[t] = running
    return returns


def compute_gigpo_details(
    trajectories: list[dict[str, Any]],
    *,
    alpha: float = 0.5,
    gamma: float = 0.9,
    fnorm: Literal["std", "none"] = "std",
    eps: float = 1e-8,
    terminal_reward_in_step_rewards: bool = False,
) -> dict[str, Any]:
    """Tính đầy đủ thành phần GiGPO: `A_E`, `A_S`, `G_t`, anchor buckets và thống kê chẩn đoán.

    Mỗi phần tử trong `trajectories` là dict gồm:
    - `"reward"`: float (phần thưởng toàn quỹ đạo `R_i`).
    - `"steps"`: list[dict], mỗi bước có `"anchor_state"` (hoặc `"env_state_hash"`) và
      tùy chọn `"step_reward"` (float) + `"action"` (str).
    - `terminal_reward_in_step_rewards`: mặc định `False` (tự động cộng `traj["reward"]` vào bước
      cuối khi tính `G_t`, kể cả khi các bước có `step_reward=0.0` hoặc `-0.25`). Chỉ đặt `True`
      khi caller đã cộng sẵn terminal reward vào `steps[-1]["step_reward"]` (như
      `build_gigpo_step_records()`).
    """
    if fnorm not in ("std", "none"):
        raise ValueError("fnorm phải là 'std' hoặc 'none'.")
    if not (0.0 < gamma <= 1.0):
        raise ValueError("gamma phải nằm trong khoảng (0, 1].")

    if not trajectories:
        return {
            "episode_rewards": [],
            "episode_advantages": [],
            "discounted_returns": [],
            "step_advantages": [],
            "combined_advantages": [],
            "anchor_groups": {},
            "anchor_groups_total": 0,
            "anchor_groups_size_gt1": 0,
            "anchor_hit_ratio": 0.0,
            "mean_abs_a_e": 0.0,
            "mean_abs_a_s": 0.0,
            "alpha": alpha,
            "gamma": gamma,
            "fnorm": fnorm,
            "terminal_reward_in_step_rewards": terminal_reward_in_step_rewards,
        }

    episode_rewards: list[float] = []
    all_discounted: list[list[float]] = []

    for traj in trajectories:
        steps = list(traj.get("steps") or [])
        ep_reward = traj.get("reward")
        imm_rewards = [float(step.get("step_reward", 0.0) or 0.0) for step in steps]
        if terminal_reward_in_step_rewards:
            resolved_ep = float(ep_reward) if ep_reward is not None else sum(imm_rewards)
        else:
            resolved_ep = float(ep_reward or 0.0)
            if steps and ep_reward is not None:
                imm_rewards[-1] += float(ep_reward)

        episode_rewards.append(resolved_ep)
        all_discounted.append(compute_discounted_returns(imm_rewards, gamma=gamma))

    episode_advantages = _group_normalize(episode_rewards, fnorm=fnorm, eps=eps)

    # Gom bước theo anchor_state (khớp env_state_hash của Trinity-RFT GiGPOAdvantageFn)
    anchor_buckets: dict[str, list[tuple[int, int, float]]] = {}
    step_advantages: list[list[float]] = [
        [0.0] * len(traj.get("steps") or []) for traj in trajectories
    ]
    for i, traj in enumerate(trajectories):
        for t, step in enumerate(traj.get("steps") or []):
            anchor = step.get("anchor_state") or step.get("env_state_hash")
            if anchor is None:
                continue
            anchor_buckets.setdefault(str(anchor), []).append(
                (i, t, all_discounted[i][t])
            )

    anchor_groups_total = len(anchor_buckets)
    anchor_groups_size_gt1 = 0
    for members in anchor_buckets.values():
        if len(members) < 2:
            continue
        anchor_groups_size_gt1 += 1
        disc_vals = [val for _, _, val in members]
        normed = _group_normalize(disc_vals, fnorm=fnorm, eps=eps)
        for (i, t, _), a_s in zip(members, normed):
            step_advantages[i][t] = a_s

    combined_advantages: list[list[float]] = []
    abs_a_e: list[float] = []
    abs_a_s: list[float] = []
    for i, traj in enumerate(trajectories):
        a_e = episode_advantages[i]
        row: list[float] = []
        for t in range(len(traj.get("steps") or [])):
            a_s = step_advantages[i][t]
            row.append(a_e + alpha * a_s)
            abs_a_e.append(abs(a_e))
            abs_a_s.append(abs(a_s))
        combined_advantages.append(row)

    anchor_hit_ratio = (
        anchor_groups_size_gt1 / anchor_groups_total if anchor_groups_total > 0 else 0.0
    )
    return {
        "episode_rewards": episode_rewards,
        "episode_advantages": episode_advantages,
        "discounted_returns": all_discounted,
        "step_advantages": step_advantages,
        "combined_advantages": combined_advantages,
        "anchor_groups": {
            k: [{"traj": i, "step": t, "G_t": round(g, 4)} for i, t, g in v]
            for k, v in anchor_buckets.items()
        },
        "anchor_groups_total": anchor_groups_total,
        "anchor_groups_size_gt1": anchor_groups_size_gt1,
        "anchor_hit_ratio": round(anchor_hit_ratio, 4),
        "mean_abs_a_e": round(sum(abs_a_e) / len(abs_a_e), 4) if abs_a_e else 0.0,
        "mean_abs_a_s": round(sum(abs_a_s) / len(abs_a_s), 4) if abs_a_s else 0.0,
        "alpha": alpha,
        "gamma": gamma,
        "fnorm": fnorm,
        "terminal_reward_in_step_rewards": terminal_reward_in_step_rewards,
    }


def compute_gigpo_advantages(
    trajectories: list[dict[str, Any]],
    *,
    alpha: float = 0.5,
    gamma: float = 0.9,
    fnorm: Literal["std", "none"] = "std",
    eps: float = 1e-8,
    terminal_reward_in_step_rewards: bool = False,
) -> list[list[float]]:
    """Trả về ma trận combined advantage `A_{i,t} = A_E[i] + alpha * A_S[i, t]` cho từng quỹ đạo."""
    details = compute_gigpo_details(
        trajectories,
        alpha=alpha,
        gamma=gamma,
        fnorm=fnorm,
        eps=eps,
        terminal_reward_in_step_rewards=terminal_reward_in_step_rewards,
    )
    return details["combined_advantages"]


def format_grpo_markdown(rollouts: list[dict[str, Any]], advantages: list[float]) -> str:
    """Định dạng bảng Markdown kết quả rollout Calculator + GRPO advantage."""
    lines = [
        "| Rollout | Tool calls | Đáp án nộp | Format OK | Verifiable Reward | GRPO Advantage `A_E` |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
    for idx, (ro, adv) in enumerate(zip(rollouts, advantages)):
        g = ro["grade"]
        ans = g["extracted_answer"]
        ans_str = f"{ans:.2f}" if isinstance(ans, (int, float)) else "(không tách được)"
        lines.append(
            f"| R{idx + 1} | {g['tool_calls']} | `{ans_str}` | {g['format_ok']} | "
            f"{g['reward']:.2f} | {adv:+.4f} |"
        )
    return "\n".join(lines)


def format_gigpo_vs_grpo_markdown(
    rollouts: list[dict[str, Any]],
    details: dict[str, Any],
) -> str:
    """Định dạng bảng so sánh GRPO thuần vs GiGPO từng bước trên ReturnsEnv."""
    lines = [
        "| Rollout | Bước | Anchor | Hành động | `G_t` | GRPO `A_E` | Step `A_S` | GiGPO `A_E + α·A_S` |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for i, ro in enumerate(rollouts):
        a_e = details["episode_advantages"][i]
        for t, step in enumerate(ro["steps"]):
            g_t = details["discounted_returns"][i][t]
            a_s = details["step_advantages"][i][t]
            comb = details["combined_advantages"][i][t]
            action = str(step.get("action", "")).replace("|", "\\|")[:38]
            lines.append(
                f"| R{i + 1} | {t} | `{step['anchor_state'][:8]}` | `{action}` | "
                f"{g_t:.3f} | {a_e:+.3f} | {a_s:+.3f} | {comb:+.3f} |"
            )
    return "\n".join(lines)
