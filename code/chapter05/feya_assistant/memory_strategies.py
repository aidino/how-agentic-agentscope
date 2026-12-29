"""Các chiến lược ký ức cốt lõi của trợ lý Feya (Chương 5).

Bao gồm 4 lớp độc lập bám sát bản chất `how-agentic` Chương 5:
1. `TemporalMemoryStore`: Ký ức hai chiều thời gian (`valid_from` vs `received_on`),
   lưu SQLite bền vững và kiểm tra phiên bản lạc quan (`commit_if_unchanged`).
2. `RelationGraphMemory`: Ký ức đồ thị quan hệ kiểu A-MEM nhẹ (ghi chú có
   keywords/tags/context, `evolve_note` giữ nguyên `content` gốc, BFS multi-hop,
   và mở rộng bằng chứng theo ngân sách ký tự cố định).
3. `UserProfileMemory`: Tổng hợp hồ sơ người dùng theo `(entity, scope)` tách bạch
   `fact` / `plan` / `pending` để tránh rò rỉ phạm vi.
4. `SummaryReadbackIndex`: Liên kết tóm tắt -> `turn_id` nguyên văn và đọc lại kèm
   láng giềng cùng phiên khi tóm tắt làm rơi chi tiết.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

MemoryStatus = Literal["fact", "plan", "pending", "retracted"]

_DEFAULT_HISTORY_PATH = Path(__file__).resolve().parents[1] / "data" / "feya_history.json"
DEFAULT_TEMPORAL_DB_PATH = (
    Path(__file__).resolve().parents[1] / "outputs" / "feya_temporal.db"
)
_WORD_RE = re.compile(r"[\w]+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text or "")]


@dataclass(frozen=True)
class TemporalEvent:
    """Một sự kiện ký ức có hai mốc thời gian (`valid_from`, `received_on`)."""

    event_id: str
    entity: str
    attribute: str
    value: str
    scope: str
    valid_from: str
    received_on: str
    status: MemoryStatus
    source_turn_id: str
    quote: str
    version: int = 1


class TemporalMemoryStore:
    """Kho ký ức thời gian hai chiều (bitemporal) lưu trên SQLite.

    Tách biệt hai câu hỏi khác nhau trong hệ thống thực tế:
    - `effective_at`: Hôm nay (hoặc ngày đang hỏi) giá trị nào *đang có hiệu lực*?
    - `known_at`: Tính tới ngày này hệ thống *đã nhận được* những thông tin nào?
    """

    def __init__(self, db_path: Path | str = DEFAULT_TEMPORAL_DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS temporal_events (
                    event_id TEXT PRIMARY KEY,
                    entity TEXT NOT NULL,
                    attribute TEXT NOT NULL,
                    value TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    received_on TEXT NOT NULL,
                    status TEXT NOT NULL,
                    source_turn_id TEXT NOT NULL,
                    quote TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_temporal_lookup
                ON temporal_events (entity, attribute, scope, valid_from, received_on)
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TemporalMemoryStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> TemporalEvent:
        return TemporalEvent(
            event_id=row["event_id"],
            entity=row["entity"],
            attribute=row["attribute"],
            value=row["value"],
            scope=row["scope"],
            valid_from=row["valid_from"],
            received_on=row["received_on"],
            status=row["status"],
            source_turn_id=row["source_turn_id"],
            quote=row["quote"],
            version=int(row["version"]),
        )

    def record_event(
        self,
        *,
        entity: str,
        attribute: str,
        value: str,
        scope: str = "general",
        valid_from: str,
        received_on: str,
        status: MemoryStatus = "fact",
        source_turn_id: str = "",
        quote: str = "",
        event_id: str | None = None,
    ) -> TemporalEvent:
        """Ghi nối thêm một phiên bản sự kiện (không xóa vật lý bản ghi cũ)."""
        eid = event_id or f"EV-{uuid.uuid4().hex[:10]}"
        with self._conn:
            row = self._conn.execute(
                """
                SELECT COALESCE(MAX(version), 0) AS max_v
                FROM temporal_events
                WHERE entity = ? AND attribute = ? AND scope = ?
                """,
                (entity, attribute, scope),
            ).fetchone()
            next_version = int(row["max_v"]) + 1 if row else 1
            self._conn.execute(
                """
                INSERT INTO temporal_events (
                    event_id, entity, attribute, value, scope,
                    valid_from, received_on, status, source_turn_id, quote, version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    entity,
                    attribute,
                    value,
                    scope,
                    valid_from,
                    received_on,
                    status,
                    source_turn_id,
                    quote,
                    next_version,
                ),
            )
        return TemporalEvent(
            event_id=eid,
            entity=entity,
            attribute=attribute,
            value=value,
            scope=scope,
            valid_from=valid_from,
            received_on=received_on,
            status=status,
            source_turn_id=source_turn_id,
            quote=quote,
            version=next_version,
        )

    def _eligible_events(
        self,
        entity: str,
        attribute: str,
        *,
        effective_at: str,
        known_at: str,
        scope: str | None = None,
    ) -> list[TemporalEvent]:
        if scope is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM temporal_events
                WHERE entity = ? AND attribute = ? AND scope = ?
                  AND received_on <= ? AND valid_from <= ?
                """,
                (entity, attribute, scope, known_at, effective_at),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM temporal_events
                WHERE entity = ? AND attribute = ?
                  AND received_on <= ? AND valid_from <= ?
                """,
                (entity, attribute, known_at, effective_at),
            ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def query_applicable(
        self,
        entity: str,
        attribute: str,
        *,
        effective_at: str,
        known_at: str,
        scope: str | None = None,
    ) -> TemporalEvent | None:
        """Chọn đúng bản ghi áp dụng theo `(valid_from, version)` lớn nhất.

        Nếu bản ghi thắng có `status == "retracted"`, trả về `None` để không
        "hồi sinh" nhầm giá trị cũ trước đó.
        """
        eligible = self._eligible_events(
            entity,
            attribute,
            effective_at=effective_at,
            known_at=known_at,
            scope=scope,
        )
        if not eligible:
            return None
        winner = max(eligible, key=lambda e: (e.valid_from, e.received_on, e.version))
        return None if winner.status == "retracted" else winner

    def query_naive_latest_received(
        self,
        entity: str,
        attribute: str,
        *,
        effective_at: str,
        known_at: str,
        scope: str | None = None,
    ) -> TemporalEvent | None:
        """Chiến lược ĐỐI CHỨNG bị lỗi: chọn nhầm theo `received_on` mới nhất.

        Dùng trong bài lab 5-2 để chứng minh bản ghi bổ sung trễ (received 19/06,
        valid_from 10/06) sẽ đè sai lên bản hiện hành (received 16/06, valid_from 18/06).
        """
        eligible = self._eligible_events(
            entity,
            attribute,
            effective_at=effective_at,
            known_at=known_at,
            scope=scope,
        )
        if not eligible:
            return None
        return max(eligible, key=lambda e: (e.received_on, e.version))

    def list_events_for_scope(
        self,
        entity: str,
        *,
        scopes: set[str],
        effective_at: str,
        known_at: str,
    ) -> list[TemporalEvent]:
        """Trả về tất cả bản ghi đang hiệu lực thuộc các `scopes` chỉ định."""
        if not scopes:
            return []
        placeholders = ",".join("?" for _ in scopes)
        rows = self._conn.execute(
            f"""
            SELECT * FROM temporal_events
            WHERE entity = ? AND scope IN ({placeholders})
              AND received_on <= ? AND valid_from <= ?
            """,
            (entity, *sorted(scopes), known_at, effective_at),
        ).fetchall()
        events = [self._row_to_event(r) for r in rows]
        latest_by_key: dict[tuple[str, str], TemporalEvent] = {}
        for ev in events:
            key = (ev.scope, ev.attribute)
            prev = latest_by_key.get(key)
            if prev is None or (ev.valid_from, ev.received_on, ev.version) > (
                prev.valid_from,
                prev.received_on,
                prev.version,
            ):
                latest_by_key[key] = ev
        return [ev for ev in latest_by_key.values() if ev.status != "retracted"]

    def commit_if_unchanged(
        self,
        event_id: str,
        *,
        expected_version: int,
        new_value: str,
        new_status: MemoryStatus | None = None,
    ) -> tuple[bool, str]:
        """Cập nhật nguyên tử có kiểm tra phiên bản (chống background consolidation ghi đè)."""
        with self._conn:
            row = self._conn.execute(
                "SELECT version, status FROM temporal_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            if row is None:
                return False, f"Không tìm thấy event_id={event_id}"
            current_version = int(row["version"])
            if current_version != expected_version:
                return (
                    False,
                    f"Xung đột phiên bản: kỳ vọng v{expected_version}, hiện tại v{current_version}",
                )
            cursor = self._conn.execute(
                """
                UPDATE temporal_events
                SET value = ?, status = ?, version = version + 1
                WHERE event_id = ? AND version = ?
                """,
                (
                    new_value,
                    new_status or row["status"],
                    event_id,
                    expected_version,
                ),
            )
            if cursor.rowcount != 1:
                return False, "Xung đột phiên bản trong giao dịch SQLite"
        return True, f"Đã cập nhật {event_id} lên v{expected_version + 1}"


@dataclass
class AMemNote:
    """Một thẻ ghi chú ngữ cảnh theo mô hình A-MEM (Zettelkasten)."""

    note_id: str
    content: str
    keywords: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    context: str = ""
    timestamp: str = ""
    source_turn_id: str = ""
    links: list[dict[str, str]] = field(default_factory=list)


class RelationGraphMemory:
    """Đồ thị quan hệ + thẻ ghi chú A-MEM nhẹ chạy thuần trong bộ nhớ/JSON."""

    def __init__(self) -> None:
        self._notes: dict[str, AMemNote] = {}
        self._edges: list[dict[str, str]] = []
        self._adjacency: dict[str, list[dict[str, str]]] = {}

    def add_note(
        self,
        *,
        content: str,
        keywords: list[str] | None = None,
        tags: list[str] | None = None,
        context: str = "",
        timestamp: str = "",
        source_turn_id: str = "",
        note_id: str | None = None,
    ) -> AMemNote:
        nid = note_id or f"N-{len(self._notes) + 1:02d}"
        note = AMemNote(
            note_id=nid,
            content=content,
            keywords=list(keywords or []),
            tags=list(tags or []),
            context=context,
            timestamp=timestamp,
            source_turn_id=source_turn_id,
        )
        self._notes[nid] = note
        return note

    def get_note(self, note_id: str) -> AMemNote | None:
        return self._notes.get(note_id)

    def link_notes(self, src_id: str, dst_id: str, *, reason: str = "") -> None:
        """Tạo liên kết hai chiều giữa hai ghi chú A-MEM."""
        if src_id not in self._notes or dst_id not in self._notes:
            raise KeyError(f"Thiếu node ghi chú: {src_id} hoặc {dst_id}")
        self._notes[src_id].links.append({"target": dst_id, "reason": reason})
        self._notes[dst_id].links.append({"target": src_id, "reason": reason})

    def evolve_note(
        self,
        note_id: str,
        *,
        add_keywords: list[str] | None = None,
        add_tags: list[str] | None = None,
        new_context: str | None = None,
    ) -> AMemNote:
        """Tiến hóa metadata ghi chú theo A-MEM nhưng giữ nguyên tuyệt đối `content` gốc."""
        note = self._notes[note_id]
        if add_keywords:
            existing_kw = set(note.keywords)
            for kw in add_keywords:
                if kw not in existing_kw:
                    note.keywords.append(kw)
                    existing_kw.add(kw)
        if add_tags:
            existing_tags = set(note.tags)
            for tag in add_tags:
                if tag not in existing_tags:
                    note.tags.append(tag)
                    existing_tags.add(tag)
        if new_context is not None:
            note.context = new_context
        return note

    def link_entities(
        self,
        src: str,
        relation: str,
        dst: str,
        *,
        source_turn_id: str = "",
        bidirectional: bool = False,
    ) -> None:
        """Thêm cạnh quan hệ có nhãn giữa hai thực thể."""
        edge = {
            "src": src,
            "relation": relation,
            "dst": dst,
            "source_turn_id": source_turn_id,
        }
        self._edges.append(edge)
        self._adjacency.setdefault(src, []).append(edge)
        if bidirectional:
            rev = {
                "src": dst,
                "relation": f"inverse:{relation}",
                "dst": src,
                "source_turn_id": source_turn_id,
            }
            self._adjacency.setdefault(dst, []).append(rev)

    def find_multihop(
        self,
        start: str,
        *,
        max_hops: int = 2,
        relation_filter: set[str] | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Duyệt BFS từ thực thể `start` tối đa `max_hops` bước."""
        queue: deque[tuple[str, int, list[str], list[str], list[str]]] = deque(
            [(start, 0, [start], [], [])]
        )
        visited: set[str] = {start}
        results: list[dict[str, Any]] = []

        while queue and len(results) < limit:
            node, depth, path, relations, turn_ids = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self._adjacency.get(node, []):
                rel = edge["relation"]
                if relation_filter is not None and rel not in relation_filter:
                    continue
                nxt = edge["dst"]
                if nxt in visited:
                    continue
                visited.add(nxt)
                new_path = [*path, nxt]
                new_rels = [*relations, rel]
                new_turns = [
                    *turn_ids,
                    *([edge["source_turn_id"]] if edge["source_turn_id"] else []),
                ]
                results.append(
                    {
                        "entity": nxt,
                        "hops": depth + 1,
                        "path": new_path,
                        "relations": new_rels,
                        "source_turn_ids": list(dict.fromkeys(new_turns)),
                    }
                )
                queue.append((nxt, depth + 1, new_path, new_rels, new_turns))
        return results

    def search_notes(self, query: str, *, top_k: int = 3) -> list[AMemNote]:
        """Tìm thẻ A-MEM theo khớp từ vựng trên content + keywords + tags + context."""
        q_tokens = Counter(_tokenize(query))
        if not q_tokens:
            return []
        scored: list[tuple[float, AMemNote]] = []
        for note in self._notes.values():
            blob = " ".join(
                [note.content, " ".join(note.keywords), " ".join(note.tags), note.context]
            )
            n_tokens = Counter(_tokenize(blob))
            overlap = sum(min(cnt, n_tokens[tok]) for tok, cnt in q_tokens.items())
            if overlap > 0:
                scored.append((overlap / math.sqrt(max(1, len(n_tokens))), note))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [note for _, note in scored[:top_k]]

    def expand_evidence(
        self,
        seed_note_ids: list[str],
        *,
        max_neighbors: int = 3,
        max_chars: int = 1200,
    ) -> dict[str, Any]:
        """Mở rộng láng giềng A-MEM trong ngân sách ký tự cố định (bài lab 5-3)."""
        included: list[AMemNote] = []
        included_ids: list[str] = []
        dropped_ids: list[str] = []
        used_chars = 0
        seen: set[str] = set()

        def _try_add(nid: str) -> bool:
            nonlocal used_chars
            if nid in seen or nid not in self._notes:
                return False
            note = self._notes[nid]
            cost = len(note.content)
            seen.add(nid)
            if used_chars + cost > max_chars:
                dropped_ids.append(nid)
                return False
            included.append(note)
            included_ids.append(nid)
            used_chars += cost
            return True

        for sid in seed_note_ids:
            _try_add(sid)

        added_neighbors = 0
        for sid in seed_note_ids:
            seed = self._notes.get(sid)
            if seed is None:
                continue
            for link in seed.links:
                if added_neighbors >= max_neighbors:
                    dropped_ids.append(link["target"])
                    continue
                if _try_add(link["target"]):
                    added_neighbors += 1

        return {
            "notes": included,
            "included_ids": included_ids,
            "dropped_ids": list(dict.fromkeys(dropped_ids)),
            "used_chars": used_chars,
        }


class UserProfileMemory:
    """Tổng hợp hồ sơ người dùng có kiểm soát phạm vi `scope` từ `TemporalMemoryStore`."""

    def __init__(self, temporal_store: TemporalMemoryStore) -> None:
        self._store = temporal_store

    def build_profile(
        self,
        entity: str,
        *,
        scope: str = "general",
        effective_at: str,
        known_at: str,
    ) -> dict[str, list[TemporalEvent]]:
        scopes = {"general", scope} if scope != "general" else {"general"}
        events = self._store.list_events_for_scope(
            entity,
            scopes=scopes,
            effective_at=effective_at,
            known_at=known_at,
        )
        # Nếu cùng một attribute có ở cả `general` và `scope`, ưu tiên `scope` cụ thể
        dedup: dict[str, TemporalEvent] = {}
        for ev in sorted(events, key=lambda e: 0 if e.scope == "general" else 1):
            dedup[ev.attribute] = ev

        grouped: dict[str, list[TemporalEvent]] = {
            "confirmed": [],
            "pending": [],
        }
        for ev in dedup.values():
            if ev.status == "pending":
                grouped["pending"].append(ev)
            else:
                grouped["confirmed"].append(ev)
        return grouped

    def render_profile(
        self,
        entity: str,
        *,
        scope: str = "general",
        effective_at: str,
        known_at: str,
    ) -> str:
        """Xuất khối hồ sơ Markdown gọn nhẹ để tiêm vào system prompt (`USER.md`-style)."""
        grouped = self.build_profile(
            entity,
            scope=scope,
            effective_at=effective_at,
            known_at=known_at,
        )
        lines = [
            f"### Hồ sơ {entity} (scope=`{scope}`, effective_at={effective_at}, known_at={known_at})"
        ]
        if grouped["confirmed"]:
            lines.append("**Đã xác nhận / kế hoạch hiện hành:**")
            for ev in grouped["confirmed"]:
                lines.append(
                    f"- [{ev.status}] {ev.attribute}: {ev.value} "
                    f"(scope={ev.scope}, valid_from={ev.valid_from}, source={ev.source_turn_id})"
                )
        if grouped["pending"]:
            lines.append("**Đang cân nhắc (pending — chưa quyết định, không ghi đè bản cũ):**")
            for ev in grouped["pending"]:
                lines.append(
                    f"- [pending] {ev.attribute}: {ev.value} (source={ev.source_turn_id})"
                )
        if not grouped["confirmed"] and not grouped["pending"]:
            lines.append("- (chưa có ký ức phù hợp trong phạm vi và mốc thời gian này)")
        return "\n".join(lines)


@dataclass(frozen=True)
class SummaryRecord:
    """Bản tóm tắt ngắn gắn chặt với các `turn_ids` gốc để đọc lại nguyên văn."""

    summary_id: str
    text: str
    turn_ids: list[str]
    scope: str = "general"
    tags: list[str] = field(default_factory=list)


class SummaryReadbackIndex:
    """Chỉ mục hai tầng: tìm nhanh trên tóm tắt rồi đọc lại nguyên văn `turn_id`."""

    def __init__(self) -> None:
        self._turns: dict[str, dict[str, str]] = {}
        self._session_order: dict[str, list[str]] = {}
        self._summaries: dict[str, SummaryRecord] = {}

    def add_raw_turn(
        self,
        turn_id: str,
        *,
        session_id: str,
        timestamp: str,
        speaker: str,
        text: str,
    ) -> None:
        self._turns[turn_id] = {
            "turn_id": turn_id,
            "session_id": session_id,
            "timestamp": timestamp,
            "speaker": speaker,
            "text": text,
        }
        order = self._session_order.setdefault(session_id, [])
        if turn_id not in order:
            order.append(turn_id)

    def add_summary(
        self,
        summary_id: str,
        *,
        text: str,
        turn_ids: list[str],
        scope: str = "general",
        tags: list[str] | None = None,
    ) -> SummaryRecord:
        record = SummaryRecord(
            summary_id=summary_id,
            text=text,
            turn_ids=list(turn_ids),
            scope=scope,
            tags=list(tags or []),
        )
        self._summaries[summary_id] = record
        return record

    def search_summaries(self, query: str, *, top_k: int = 3) -> list[SummaryRecord]:
        q_tokens = Counter(_tokenize(query))
        if not q_tokens:
            return []
        scored: list[tuple[float, SummaryRecord]] = []
        for rec in self._summaries.values():
            blob = f"{rec.text} {' '.join(rec.tags)} {rec.scope}"
            r_tokens = Counter(_tokenize(blob))
            overlap = sum(min(cnt, r_tokens[tok]) for tok, cnt in q_tokens.items())
            if overlap > 0:
                scored.append((overlap / math.sqrt(max(1, len(r_tokens))), rec))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [rec for _, rec in scored[:top_k]]

    def readback_by_turn_ids(
        self,
        turn_ids: list[str],
        *,
        neighbor_window: int = 0,
        max_chars: int = 1500,
    ) -> list[dict[str, str]]:
        """Trả về nguyên văn các `turn_id` (kèm láng giềng cùng phiên nếu `neighbor_window > 0`)."""
        expanded_ids: list[str] = []
        seen: set[str] = set()
        for tid in turn_ids:
            turn = self._turns.get(tid)
            if turn is None:
                continue
            if neighbor_window <= 0:
                if tid not in seen:
                    expanded_ids.append(tid)
                    seen.add(tid)
                continue
            order = self._session_order.get(turn["session_id"], [tid])
            idx = order.index(tid)
            start = max(0, idx - neighbor_window)
            end = min(len(order), idx + neighbor_window + 1)
            for cand in order[start:end]:
                if cand not in seen:
                    expanded_ids.append(cand)
                    seen.add(cand)

        output: list[dict[str, str]] = []
        used = 0
        for tid in expanded_ids:
            turn = self._turns[tid]
            cost = len(turn["text"])
            if used + cost > max_chars and output:
                break
            output.append(dict(turn))
            used += cost
        return output

    def readback_raw_turns(
        self,
        summary_id: str,
        *,
        neighbor_window: int = 0,
        max_chars: int = 1500,
    ) -> list[dict[str, str]]:
        """Đọc lại các lượt thoại gốc ứng với một `summary_id`."""
        rec = self._summaries.get(summary_id)
        if rec is None:
            return []
        return self.readback_by_turn_ids(
            rec.turn_ids,
            neighbor_window=neighbor_window,
            max_chars=max_chars,
        )

    def get_all_raw_turns(self) -> list[dict[str, str]]:
        """Trả toàn bộ lượt thoại gốc theo đúng thứ tự phiên."""
        out: list[dict[str, str]] = []
        for order in self._session_order.values():
            for tid in order:
                out.append(dict(self._turns[tid]))
        return out


def load_feya_history(path: Path | None = None) -> dict[str, Any]:
    """Đọc fixture `feya_history.json`."""
    target = path or _DEFAULT_HISTORY_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def populate_stores_from_history(
    history_data: dict[str, Any],
    *,
    temporal_store: TemporalMemoryStore,
) -> tuple[RelationGraphMemory, SummaryReadbackIndex]:
    """Nạp đồng bộ `TemporalMemoryStore`, `RelationGraphMemory` và `SummaryReadbackIndex`."""
    for ev in history_data.get("temporal_events", []):
        temporal_store.record_event(
            entity=ev["entity"],
            attribute=ev["attribute"],
            value=ev["value"],
            scope=ev.get("scope", "general"),
            valid_from=ev["valid_from"],
            received_on=ev["received_on"],
            status=ev.get("status", "fact"),
            source_turn_id=ev.get("source_turn_id", ""),
            quote=ev.get("quote", ""),
        )

    graph = RelationGraphMemory()
    for note in history_data.get("amem_notes", []):
        graph.add_note(
            note_id=note["note_id"],
            content=note["content"],
            keywords=note.get("keywords", []),
            tags=note.get("tags", []),
            context=note.get("context", ""),
            timestamp=note.get("timestamp", ""),
            source_turn_id=note.get("source_turn_id", ""),
        )
    for rel in history_data.get("relations", []):
        graph.link_entities(
            rel["src"],
            rel["relation"],
            rel["dst"],
            source_turn_id=rel.get("source_turn_id", ""),
        )
    for link in history_data.get("note_links", []):
        graph.link_notes(link["src"], link["dst"], reason=link.get("reason", ""))

    summaries = SummaryReadbackIndex()
    for sess in history_data.get("sessions", []):
        sid = sess["session_id"]
        for turn in sess.get("turns", []):
            summaries.add_raw_turn(
                turn["turn_id"],
                session_id=sid,
                timestamp=turn["timestamp"],
                speaker=turn["speaker"],
                text=turn["text"],
            )
        if sess.get("summary"):
            summaries.add_summary(
                f"SUM-{sid}",
                text=sess["summary"],
                turn_ids=sess.get("summary_turn_ids", []),
                scope="general",
                tags=[sess.get("date", "")],
            )
    return graph, summaries
