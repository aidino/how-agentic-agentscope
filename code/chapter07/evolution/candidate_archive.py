"""Kho lưu trữ ứng viên chống thoái hóa (`CandidateArchive`).

Mọi artifact runtime mặc định nằm dưới `code/chapter07/outputs/candidate_archive/` (đã gitignore).
Nguyên tắc thiết kế (theo `how-agentic` Mục 7.4.3 & 7.5.3):
- Lịch sử ứng viên mang tính append-only (từ chối ghi đè `version_id` đã tồn tại).
- Chốt chặn chống thoái hóa (anti-regression gate): `active_version_id` chỉ tự động nâng cấp
  khi điểm số ứng viên mới CAO HƠN NGẶT phiên bản đang kích hoạt.
- `select_best()` luôn trả ứng viên đạt điểm cao nhất trong toàn kho.
- `rollback(version_id)` đổi lại phiên bản kích hoạt cho các tác vụ tương lai mà không xóa
  lịch sử ứng viên hay dữ liệu nghiệm thu đã xảy ra; đồng thời ghim `pinned_by_rollback=True`
  để các ứng viên yếu hơn đỉnh lịch sử (vd: `v4=0.5` khi `v2=0.9` đã tồn tại) không tự động
  được promote đè lên bản vừa rollback.

Lưu ý production:
- Triển khai hiện tại chỉ an toàn cho **đơn tiến trình** (chưa có file lock); hệ thống nhiều
  worker cần khóa tệp (`flock`) hoặc giao dịch cơ sở dữ liệu.
- Thay vì chỉ dùng một điểm số vô hướng (scalar averaging) dễ che lấp thoái hóa cục bộ, hệ
  thống thật nên lưu **vector kiểm thử hồi quy đa tác vụ** và chặn promote nếu bất kỳ tác vụ
  bắt buộc nào bị tụt điểm.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_ARCHIVE_DIR = Path(__file__).resolve().parents[1] / "outputs" / "candidate_archive"
_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


@dataclass
class CandidateRecord:
    """Một bản ghi phiên bản ứng viên (kỹ năng `SKILL.md` hoặc mã nguồn công cụ)."""

    version_id: str
    artifact: str
    score: float
    notes: str = ""
    parent_id: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateRecord:
        return cls(
            version_id=str(data["version_id"]),
            artifact=str(data["artifact"]),
            score=float(data["score"]),
            notes=str(data.get("notes", "")),
            parent_id=data.get("parent_id"),
            metrics=dict(data.get("metrics") or {}),
            created_at=str(data.get("created_at", "")),
        )


class CandidateArchive:
    """Kho lưu trữ bền vững cho các phiên bản ứng viên kèm anti-regression gate và rollback."""

    def __init__(self, archive_dir: Path | str = DEFAULT_ARCHIVE_DIR) -> None:
        self.archive_dir = Path(archive_dir)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self._artifacts_dir = self.archive_dir / "artifacts"
        self._artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.archive_dir / "archive.json"
        self._records: dict[str, CandidateRecord] = {}
        self._order: list[str] = []
        self._active_version_id: str | None = None
        self._pinned_by_rollback: bool = False
        self._history: list[dict[str, Any]] = []
        self._load()

    def _validate_version_id(self, version_id: str) -> str:
        vid = (version_id or "").strip()
        if not _VERSION_ID_RE.fullmatch(vid) or ".." in vid:
            raise ValueError(
                f"version_id không hợp lệ: {version_id!r}. "
                "Chỉ chấp nhận chữ cái, chữ số, '_', '-', '.' (không chứa '..' hay '/')."
            )
        return vid

    def _load(self) -> None:
        if not self._index_path.is_file():
            return
        raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        self._records = {}
        self._order = []
        for entry in raw.get("candidates", []):
            rec = CandidateRecord.from_dict(entry)
            self._records[rec.version_id] = rec
            self._order.append(rec.version_id)
        self._active_version_id = raw.get("active_version_id")
        self._pinned_by_rollback = bool(raw.get("pinned_by_rollback", False))
        self._history = list(raw.get("history", []))

    def _save(self) -> None:
        payload = {
            "active_version_id": self._active_version_id,
            "pinned_by_rollback": self._pinned_by_rollback,
            "candidates": [self._records[vid].to_dict() for vid in self._order],
            "history": self._history,
        }
        _atomic_write_text(
            self._index_path,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def record_candidate(
        self,
        version_id: str,
        artifact: str,
        score: float,
        notes: str = "",
        *,
        parent_id: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> CandidateRecord:
        """Ghi thêm ứng viên mới (append-only). Chỉ tự kích hoạt nếu điểm cao hơn bản đang dùng."""
        vid = self._validate_version_id(version_id)
        if vid in self._records:
            raise ValueError(f"version_id '{vid}' đã tồn tại trong archive (không cho phép ghi đè).")
        numeric_score = float(score)
        if not math.isfinite(numeric_score):
            raise ValueError(f"Điểm số phải là số thực hữu hạn, nhận: {score!r}")
        if parent_id is not None and parent_id not in self._records:
            raise KeyError(f"parent_id '{parent_id}' chưa tồn tại trong archive.")

        now = datetime.now(timezone.utc).isoformat()
        rec = CandidateRecord(
            version_id=vid,
            artifact=artifact,
            score=numeric_score,
            notes=notes,
            parent_id=parent_id,
            metrics=dict(metrics or {}),
            created_at=now,
        )
        artifact_path = self._artifacts_dir / f"{vid}.txt"
        # Ghi artifact ra đĩa TRƯỚC khi biến đổi bộ nhớ để lỗi I/O không làm bẩn state.
        _atomic_write_text(artifact_path, artifact)

        historical_best_score = (
            max(r.score for r in self._records.values()) if self._records else None
        )
        prev_active = self._active_version_id
        prev_pinned = self._pinned_by_rollback
        promoted = False
        new_pinned = self._pinned_by_rollback
        if self._active_version_id is None:
            next_active = vid
            promoted = True
            new_pinned = False
        elif self._pinned_by_rollback:
            if historical_best_score is not None and numeric_score > historical_best_score:
                next_active = vid
                promoted = True
                new_pinned = False
            else:
                next_active = self._active_version_id
        else:
            current_active = self._records[self._active_version_id]
            if numeric_score > current_active.score:
                next_active = vid
                promoted = True
            else:
                next_active = self._active_version_id

        self._records[vid] = rec
        self._order.append(vid)
        self._active_version_id = next_active
        self._pinned_by_rollback = new_pinned
        self._history.append(
            {
                "event": "record_promoted" if promoted else "record_retained",
                "version_id": vid,
                "score": numeric_score,
                "active_version_id": self._active_version_id,
                "pinned_by_rollback": self._pinned_by_rollback,
                "timestamp": now,
            }
        )
        try:
            self._save()
        except BaseException:
            self._records.pop(vid, None)
            if self._order and self._order[-1] == vid:
                self._order.pop()
            self._active_version_id = prev_active
            self._pinned_by_rollback = prev_pinned
            self._history.pop()
            if artifact_path.exists():
                artifact_path.unlink()
            raise
        return rec

    def select_best(self) -> CandidateRecord:
        """Trả về ứng viên có điểm số cao nhất trong toàn bộ kho lưu trữ."""
        if not self._order:
            raise ValueError("CandidateArchive hiện đang trống.")
        best_vid = max(self._order, key=lambda vid: self._records[vid].score)
        return self._records[best_vid]

    def get_active(self) -> CandidateRecord:
        """Trả về phiên bản hiện đang được kích hoạt cho các tác vụ tương lai."""
        if self._active_version_id is None or self._active_version_id not in self._records:
            raise ValueError("CandidateArchive chưa có phiên bản nào được kích hoạt.")
        return self._records[self._active_version_id]

    def get(self, version_id: str) -> CandidateRecord:
        """Truy vấn một phiên bản cụ thể theo `version_id`."""
        if version_id not in self._records:
            raise KeyError(f"Không tìm thấy phiên bản '{version_id}' trong archive.")
        return self._records[version_id]

    def list_candidates(self) -> list[CandidateRecord]:
        """Trả về toàn bộ lịch sử ứng viên theo thứ tự ghi nhận."""
        return [self._records[vid] for vid in self._order]

    def rollback(self, version_id: str) -> CandidateRecord:
        """Chuyển lại phiên bản kích hoạt về một `version_id` cũ và ghim chống auto-promote yếu hơn đỉnh."""
        if version_id not in self._records:
            raise KeyError(f"Không thể rollback về '{version_id}' vì chưa tồn tại trong archive.")
        prev_active = self._active_version_id
        prev_pinned = self._pinned_by_rollback
        self._active_version_id = version_id
        self._pinned_by_rollback = True
        self._history.append(
            {
                "event": "rollback",
                "version_id": version_id,
                "active_version_id": version_id,
                "pinned_by_rollback": True,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        try:
            self._save()
        except BaseException:
            self._active_version_id = prev_active
            self._pinned_by_rollback = prev_pinned
            self._history.pop()
            raise
        return self._records[version_id]

    @property
    def pinned_by_rollback(self) -> bool:
        """True nếu phiên bản active đang được ghim bởi rollback (chặn promote bản yếu hơn đỉnh cũ)."""
        return self._pinned_by_rollback

    @property
    def history(self) -> list[dict[str, Any]]:
        """Bản sao lịch sử kích hoạt / chặn thoái hóa / rollback."""
        return list(self._history)
