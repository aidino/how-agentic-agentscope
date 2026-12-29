"""Quản trị ngân sách runtime, quyền thực thi rõ ràng và ghi chú bàn giao khi dừng."""

from __future__ import annotations

import hashlib
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agentscope.middleware import ReplyBudgetControlMiddleware
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionMode,
    PermissionRule,
)


def build_reply_budget_middleware(
    token_budget: float,
    *,
    input_token_weight: float = 1.0,
    output_token_weight: float = 1.0,
    hint_message: str | None = None,
) -> ReplyBudgetControlMiddleware:
    """Tạo `ReplyBudgetControlMiddleware` gốc của AgentScope 2.0.13."""
    if token_budget <= 0:
        raise ValueError(f"token_budget phải > 0, nhận được {token_budget}.")
    kwargs: dict[str, Any] = {
        "token_budget": token_budget,
        "input_token_weight": input_token_weight,
        "output_token_weight": output_token_weight,
    }
    if hint_message is not None:
        kwargs["hint_message"] = hint_message
    return ReplyBudgetControlMiddleware(**kwargs)


def build_workbench_permission_context(
    *,
    allow_bash_prefixes: list[str] | None = None,
    allow_write_globs: list[str] | None = None,
    deny_bash_patterns: list[str] | None = None,
) -> PermissionContext:
    """Tạo `PermissionContext` ở chế độ `DEFAULT` với `allow_rules`/`deny_rules` minh bạch.

    Không bao giờ gắn `is_read_only=True` giả cho `Bash`/`Write` hay bật `BYPASS` mặc định.
    """
    allow_rules: dict[str, list[PermissionRule]] = {}
    deny_rules: dict[str, list[PermissionRule]] = {}

    if allow_bash_prefixes:
        allow_rules["Bash"] = [
            PermissionRule(
                tool_name="Bash",
                rule_content=pattern,
                behavior=PermissionBehavior.ALLOW,
                source="workbench_policy",
            )
            for pattern in allow_bash_prefixes
        ]
    if allow_write_globs:
        allow_rules["Write"] = [
            PermissionRule(
                tool_name="Write",
                rule_content=pattern,
                behavior=PermissionBehavior.ALLOW,
                source="workbench_policy",
            )
            for pattern in allow_write_globs
        ]
    if deny_bash_patterns:
        deny_rules["Bash"] = [
            PermissionRule(
                tool_name="Bash",
                rule_content=pattern,
                behavior=PermissionBehavior.DENY,
                source="workbench_policy",
            )
            for pattern in deny_bash_patterns
        ]

    return PermissionContext(
        mode=PermissionMode.DEFAULT,
        allow_rules=allow_rules,
        deny_rules=deny_rules,
    )


def _default_deadline(ttl_seconds: int = 600) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).isoformat()


@dataclass
class DurableBudget:
    """Ngân sách gắn với vòng đời tác vụ (lưu bền vững để restart không làm mới hạn mức)."""

    task_id: str
    max_attempts: int
    attempts_used: int = 0
    deadline_at: str = field(default_factory=_default_deadline)

    def __post_init__(self) -> None:
        if self.max_attempts < 0:
            raise ValueError("max_attempts phải >= 0.")
        if self.attempts_used < 0:
            raise ValueError("attempts_used phải >= 0.")

    @property
    def remaining_attempts(self) -> int:
        return max(0, self.max_attempts - self.attempts_used)

    @property
    def is_expired(self) -> bool:
        deadline = datetime.fromisoformat(self.deadline_at)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= deadline

    def consume_attempt(self) -> bool:
        """Kiểm tra hạn mức + deadline và trừ 1 lượt; trả `False` nếu đã chạm trần.

        Trong môi trường đa tiến trình production, cặp kiểm tra–trừ này phải nằm trong
        một transaction SQL (hoặc Lua script Redis) để chặn race condition.
        """
        if self.is_expired or self.attempts_used >= self.max_attempts:
            return False
        self.attempts_used += 1
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "max_attempts": self.max_attempts,
            "attempts_used": self.attempts_used,
            "deadline_at": self.deadline_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DurableBudget":
        return cls(
            task_id=str(data["task_id"]),
            max_attempts=int(data["max_attempts"]),
            attempts_used=int(data.get("attempts_used", 0)),
            deadline_at=str(data["deadline_at"]),
        )


def compute_file_digest(path: Path) -> str:
    """Tính mã băm SHA-256 của tệp đầu ra để gắn chặt kết quả kiểm tra với đúng phiên bản."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_digest_keys(
    existing_files: list[Path],
    base_dir: Path | None,
) -> list[tuple[Path, str]]:
    """Sinh khóa định danh duy nhất cho từng tệp, tránh ghi đè khi trùng basename."""
    deduped: list[Path] = []
    seen_resolved: set[Path] = set()
    for path in existing_files:
        resolved = path.resolve()
        if resolved not in seen_resolved:
            seen_resolved.add(resolved)
            deduped.append(resolved)

    if base_dir is not None:
        base_root = Path(base_dir).resolve()
        pairs: list[tuple[Path, str]] = []
        for resolved in deduped:
            try:
                key = resolved.relative_to(base_root).as_posix()
            except ValueError:
                key = resolved.as_posix()
            pairs.append((resolved, key))
        return pairs

    counts = Counter(p.name for p in deduped)
    colliding = [p for p in deduped if counts[p.name] > 1]
    common_parent: Path | None = None
    if len(colliding) > 1:
        try:
            common_parent = Path(os.path.commonpath([str(p.parent) for p in colliding]))
        except ValueError:
            common_parent = None

    pairs = []
    used_keys: set[str] = set()
    for resolved in deduped:
        if counts[resolved.name] == 1:
            key = resolved.name
        elif common_parent is not None:
            key = resolved.relative_to(common_parent).as_posix()
        else:
            key = resolved.as_posix()
        if key in used_keys:
            key = resolved.as_posix()
        used_keys.add(key)
        pairs.append((resolved, key))
    return pairs


def build_handoff_note(
    *,
    stop_reason: str,
    files: list[Path],
    last_check: dict[str, Any] | None,
    budget: DurableBudget,
    unconfirmed_ops: list[str] | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Tạo ghi chú bàn giao xác định (0 lệnh gọi LLM, không thay đổi `budget`).

    Cấu trúc bám theo bài thiết kế dừng–bàn giao của Chương 10.6: nêu rõ lý do dừng,
    danh sách tệp giữ lại, trạng thái kiểm tra ràng buộc bằng SHA-256 và việc cần làm tiếp.
    Khi truyền `base_dir`, khóa trong `file_digests`/`saved_files` là đường dẫn tương đối POSIX
    so với `base_dir`. Nếu bỏ trống `base_dir` nhưng có các tệp trùng tên ở thư mục con khác
    nhau, hàm tự mở rộng khóa để không bao giờ ghi đè âm thầm mã băm SHA-256.
    """
    existing_files = [p for p in files if p.exists() and p.is_file()]
    keyed_files = _build_digest_keys(existing_files, base_dir=base_dir)
    current_digests = {key: compute_file_digest(path) for path, key in keyed_files}
    pending_ops = list(unconfirmed_ops or [])

    if not existing_files:
        check_status = "chưa có tệp đầu ra"
    elif last_check is None:
        check_status = "chưa kiểm tra"
    else:
        recorded_digests = last_check.get("file_digests")
        if recorded_digests != current_digests:
            check_status = "tệp đã thay đổi sau khi kiểm tra, cần kiểm tra lại"
        elif last_check.get("passed") is True:
            check_status = "đã đạt kiểm tra (khớp SHA-256)"
        else:
            detail = last_check.get("detail") or "không đạt điều kiện nghiệm thu"
            check_status = f"chưa đạt kiểm tra: {detail}"

    next_actions: list[str] = []
    if pending_ops:
        next_actions.append(
            f"Đối soát kết quả thực tế của các operation chưa xác nhận: {', '.join(pending_ops)}."
        )
    if not existing_files:
        next_actions.append("Không có bản nháp nào để bàn giao; kiểm tra log lỗi trước khi chạy lại.")
    elif check_status.startswith("tệp đã thay đổi"):
        next_actions.append("Chạy lại bộ kiểm tra nghiệm thu trên phiên bản tệp mới nhất.")
    elif check_status == "chưa kiểm tra" or check_status.startswith("chưa đạt"):
        next_actions.append("Kiểm tra thủ công hoặc sửa bản nháp hiện có trước khi phát hành.")
    else:
        next_actions.append("Tệp đã qua kiểm tra tự động; có thể xem xét bàn giao cho người dùng.")

    if budget.remaining_attempts == 0 or budget.is_expired or stop_reason == "budget_exhausted":
        next_actions.append(
            "Ngân sách đã cạn hoặc hết hạn: không tự động chạy tiếp trên cùng task nếu chưa cấp ngân sách mới."
        )

    return {
        "task_id": budget.task_id,
        "stop_reason": stop_reason,
        "saved_files": sorted(current_digests.keys()),
        "file_digests": current_digests,
        "check_status": check_status,
        "attempts_used": budget.attempts_used,
        "remaining_attempts": budget.remaining_attempts,
        "deadline_at": budget.deadline_at,
        "unconfirmed_ops": pending_ops,
        "next_actions": next_actions,
    }
