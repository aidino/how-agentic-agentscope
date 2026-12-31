"""Hybrid RAG Course Indexer (ZvecStore ∪ BM25 + RRF) và Standalone ApiSymbolIndex."""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import logging
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from agentscope.embedding import EmbeddingModelBase
from agentscope.message import TextBlock
from agentscope.rag import Chunk, KnowledgeBase, VectorSearchResult, ZvecStore
from chapter04.travel_assistant.rag_setup import compute_bm25_scores
from shared.embeddings import LocalEmbeddingModel

from final_project.consultant.config import DEFAULT_OUTPUTS_DIR, REPO_ROOT

logger = logging.getLogger(__name__)

DEFAULT_SKILLS_DIR: Path = Path(__file__).resolve().parent / "skills"
DEFAULT_INDEX_DIR: Path = DEFAULT_OUTPUTS_DIR / "course_index"
DEFAULT_COLLECTION_NAME = "course_hybrid_index"
DEFAULT_MAX_CHUNK_CHARS = 1200
DEFAULT_RRF_K = 60
MAX_EXCERPT_LINES = 300

# API v0/v1 thật sự không tồn tại trong agentscope==2.0.13.
# Lưu ý: agentscope.formatter.OpenAIChatFormatter tồn tại hợp lệ nên KHÔNG nằm ở đây.
BANNED_LEGACY_APIS: frozenset[str] = frozenset(
    {
        "agentscope.agents",
        "InMemoryMemory",
        "agentscope.init",
        "ReActAgent",
        "DialogAgent",
        "ServiceToolkit",
        "ModelWrapperBase",
        "agentscope.pipelines",
    }
)

_SEED_AGENTSCOPE_SYMBOLS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("agentscope.agent", "Agent", ("ch01",)),
    ("agentscope.sop", "SOPEngine", ("ch06",)),
    ("agentscope.app", "create_app", ("ch10",)),
    ("agentscope.formatter", "OpenAIChatFormatter", ("ch01", "ch03")),
    ("agentscope.model", "OpenAIChatModel", ("ch01",)),
    ("agentscope.credential", "OpenAICredential", ("ch01",)),
    ("agentscope.model", "DeepSeekChatModel", ("ch01",)),
    ("agentscope.credential", "DeepSeekCredential", ("ch01",)),
)

_SKIP_DIR_NAMES = frozenset({"tests", "outputs", ".tmp", "__pycache__", "final_project"})
_CHAPTER_DIR_RE = re.compile(r"^chapter(\d{2})$")
_CHAPTER_MD_RE = re.compile(r"chapter(\d{2})\.md$")
_MD_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")
_MD_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")
_MD_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")

_CHAPTER_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    "ch01": (
        ("agent loop", 3),
        ("vong lap", 3),
        ("react", 2),
        ("event", 2),
        ("trace", 2),
        ("console", 2),
        ("tro ly", 1),
        ("assistant", 1),
    ),
    "ch02": (
        ("tool", 3),
        ("tools", 3),
        ("cong cu", 3),
        ("mcp", 4),
        ("skill", 3),
        ("permission", 4),
        ("hitl", 4),
        ("phe duyet", 3),
        ("ket noi", 3),
        ("connect", 2),
        ("ssh", 3),
        ("api", 2),
        ("server", 2),
        ("quyen", 2),
        ("bash", 2),
    ),
    "ch03": (
        ("context", 4),
        ("ngu canh", 4),
        ("token", 3),
        ("budget", 3),
        ("offload", 4),
        ("offloader", 4),
        ("compact", 3),
        ("prefix cache", 4),
        ("cache", 2),
        ("router", 3),
        ("log", 3),
        ("logs", 3),
        ("nhat ky", 3),
        ("theo doi", 3),
        ("monitor", 3),
        ("monitoring", 3),
        ("giam sat", 3),
        ("toi uu", 2),
        ("server", 1),
    ),
    "ch04": (
        ("rag", 5),
        ("zvec", 5),
        ("bm25", 5),
        ("hybrid", 3),
        ("knowledge", 3),
        ("tri thuc", 3),
        ("tai lieu", 3),
        ("document", 2),
        ("pdf", 2),
        ("tra cuu", 3),
        ("tim kiem", 2),
        ("trich dan", 3),
        ("citation", 3),
        ("embed", 3),
        ("embedding", 3),
        ("vector", 3),
    ),
    "ch05": (
        ("memory", 4),
        ("reme", 5),
        ("recall", 4),
        ("tri nho", 4),
        ("ky uc", 4),
        ("nho so thich", 4),
        ("so thich", 3),
        ("nho", 2),
        ("profile", 3),
        ("timeline", 3),
        ("cross-session", 4),
        ("phien truoc", 3),
        ("ca nhan hoa", 3),
    ),
    "ch06": (
        ("multi-agent", 5),
        ("da tac tu", 5),
        ("nhieu agent", 4),
        ("team", 3),
        ("sop", 4),
        ("sopengine", 5),
        ("pipeline", 3),
        ("handoff", 4),
        ("reconcil", 3),
        ("critic", 3),
        ("dieu phoi", 3),
        ("workflow", 2),
    ),
    "ch07": (
        ("self-evolv", 5),
        ("tu tien hoa", 5),
        ("self-correct", 4),
        ("tu sua", 4),
        ("hot-reload", 4),
        ("archive", 3),
        ("skill.md", 3),
        ("hoc tu loi", 4),
        ("evolve", 3),
    ),
    "ch08": (
        ("rl", 4),
        ("grpo", 5),
        ("gigpo", 5),
        ("reward", 4),
        ("phan thuong", 4),
        ("rollout", 4),
        ("trajectory", 4),
        ("openjudge", 4),
        ("judge", 3),
        ("cham diem", 3),
        ("danh gia", 2),
    ),
    "ch09": (
        ("embodied", 5),
        ("robot", 5),
        ("physical", 4),
        ("steering", 4),
        ("sensor", 3),
        ("cam bien", 3),
        ("realtime", 3),
        ("safety", 3),
        ("an toan", 2),
        ("canh bao", 2),
        ("alert", 2),
        ("dieu khien", 2),
    ),
    "ch10": (
        ("sandbox", 5),
        ("bwrap", 5),
        ("bubblewrap", 5),
        ("sqlite", 4),
        ("checkpoint", 4),
        ("resume", 3),
        ("fastapi", 4),
        ("service", 3),
        ("http", 2),
        ("sse", 3),
        ("concurrent", 3),
        ("scheduler", 3),
        ("production", 3),
        ("ha tang", 3),
        ("co lap", 3),
        ("server", 3),
        ("theo doi", 2),
        ("monitor", 2),
        ("monitoring", 2),
        ("giam sat", 2),
        ("canh bao", 2),
        ("alert", 2),
        ("deploy", 3),
        ("docker", 2),
    ),
}

__all__ = [
    "ApiSymbolEntry",
    "ApiSymbolIndex",
    "BANNED_LEGACY_APIS",
    "CourseChunk",
    "CourseIndexer",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_INDEX_DIR",
    "DEFAULT_SKILLS_DIR",
    "build_api_symbol_index",
    "detect_relevant_chapters",
]


@dataclass
class CourseChunk:
    """Một đoạn nội dung (Markdown hoặc Python) kèm vị trí dòng chính xác."""

    chunk_id: str
    source_path: str
    chapter: str
    section_title: str
    line_start: int
    line_end: int
    kind: Literal["doc", "code"]
    text: str

    def searchable_text(self) -> str:
        """Chuỗi tăng ngữ cảnh cho BM25 và embedding (không làm bẩn `text` gốc)."""
        return f"{self.source_path} [{self.chapter}] {self.section_title}\n{self.text}"


@dataclass
class ApiSymbolEntry:
    """Thông tin chữ ký thật của một biểu tượng `agentscope.*` trong bản 2.0.13."""

    module: str
    symbol: str
    signature: str
    chapters: list[str]
    kind: str
    doc_summary: str


@dataclass
class ApiSymbolIndex:
    """Chỉ mục API tách biệt: allowlist Standalone (`agentscope_api`) vs tham chiếu khóa học."""

    agentscope_api: dict[str, ApiSymbolEntry]
    course_patterns: dict[str, list[str]]
    banned_apis: list[str]

    def save(self, path: Path) -> None:
        """Ghi chỉ mục API ra tệp JSON UTF-8."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agentscope_api": {
                key: asdict(entry)
                for key, entry in sorted(self.agentscope_api.items())
            },
            "course_patterns": {
                key: list(values)
                for key, values in sorted(self.course_patterns.items())
            },
            "banned_apis": list(self.banned_apis),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> ApiSymbolIndex:
        """Đọc chỉ mục API từ tệp JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = {
            key: ApiSymbolEntry(
                module=str(item["module"]),
                symbol=str(item["symbol"]),
                signature=str(item.get("signature", "")),
                chapters=list(item.get("chapters", [])),
                kind=str(item.get("kind", "symbol")),
                doc_summary=str(item.get("doc_summary", "")),
            )
            for key, item in raw.get("agentscope_api", {}).items()
        }
        patterns = {
            str(key): [str(v) for v in values]
            for key, values in raw.get("course_patterns", {}).items()
        }
        banned = [str(item) for item in raw.get("banned_apis", sorted(BANNED_LEGACY_APIS))]
        return cls(
            agentscope_api=entries,
            course_patterns=patterns,
            banned_apis=banned,
        )

    def has_agentscope_symbol(self, module: str, symbol: str) -> bool:
        """Kiểm tra biểu tượng `(module, symbol)` có trong allowlist `agentscope.*` hay không."""
        if not module.startswith("agentscope"):
            return False
        key = f"{module}.{symbol}"
        return key in self.agentscope_api

    def lookup(self, query: str, *, limit: int = 10) -> list[ApiSymbolEntry]:
        """Tìm nhanh biểu tượng `agentscope.*` theo tên symbol, module hoặc mô tả."""
        if limit <= 0:
            return []
        folded = _fold_text(query).strip()
        if not folded:
            return sorted(
                self.agentscope_api.values(),
                key=lambda e: (e.module, e.symbol),
            )[:limit]

        q_tokens = [tok for tok in re.split(r"[^a-z0-9_.]+", folded) if tok]
        scored: list[tuple[int, str, ApiSymbolEntry]] = []
        for key, entry in self.agentscope_api.items():
            sym_low = entry.symbol.lower()
            mod_low = entry.module.lower()
            full_low = key.lower()
            doc_low = _fold_text(entry.doc_summary)
            chap_str = " ".join(entry.chapters).lower()

            score = 0
            if folded == sym_low or folded == full_low:
                score += 100
            elif folded in sym_low:
                score += 40
            elif folded in full_low:
                score += 25

            for tok in q_tokens:
                if tok == sym_low:
                    score += 50
                elif tok in sym_low:
                    score += 16
                elif tok in mod_low:
                    score += 10
                elif tok in chap_str:
                    score += 8
                elif tok in doc_low:
                    score += 5

            if score > 0:
                scored.append((score, key, entry))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [entry for _, _, entry in scored[:limit]]

    def format_compact(
        self,
        chapters: list[str] | None = None,
        *,
        max_chars: int = 3600,
    ) -> str:
        """Định dạng bảng chữ ký API gọn nhẹ để nạp vào prompt CodeBuilder (≤ `max_chars`)."""
        if max_chars <= 0:
            return ""
        chapter_order = [ch.lower() for ch in chapters] if chapters else []
        chapter_set = set(chapter_order)
        entries = list(self.agentscope_api.values())
        if chapter_set:
            buckets: dict[str, list[ApiSymbolEntry]] = {ch: [] for ch in chapter_order}
            seen_keys: set[str] = set()
            for ch in chapter_order:
                ch_entries = [
                    e for e in entries if ch in {item.lower() for item in e.chapters}
                ]
                # Ưu tiên biểu tượng đặc thù của chương (ít chương dùng chung) trước biểu tượng toàn cục.
                ch_entries.sort(key=lambda e: (len(e.chapters), e.module, e.symbol))
                buckets[ch] = ch_entries
            interleaved: list[ApiSymbolEntry] = []
            idx = 0
            while True:
                progressed = False
                for ch in chapter_order:
                    if idx < len(buckets[ch]):
                        cand = buckets[ch][idx]
                        full_key = f"{cand.module}.{cand.symbol}"
                        if full_key not in seen_keys:
                            interleaved.append(cand)
                            seen_keys.add(full_key)
                        progressed = True
                if not progressed:
                    break
                idx += 1
            if len(interleaved) < 8:
                for e in sorted(entries, key=lambda item: (item.module, item.symbol)):
                    full_key = f"{e.module}.{e.symbol}"
                    if full_key not in seen_keys:
                        interleaved.append(e)
                        seen_keys.add(full_key)
                    if len(interleaved) >= 12:
                        break
            entries = interleaved
        else:
            entries.sort(
                key=lambda e: (
                    min(e.chapters) if e.chapters else "zz",
                    e.module,
                    e.symbol,
                )
            )

        lines: list[str] = ["Allowlist API agentscope==2.0.13 (Standalone, cam shared.*/chapter*.*):"]
        used = len(lines[0])
        banned_line = (
            "Cam API cu: " + ", ".join(self.banned_apis) if self.banned_apis else ""
        )
        # Đặt trước chỗ cho dòng nhắc API cấm khi max_chars đủ chứa header + dòng này.
        reserve = (
            len(banned_line) + 1
            if banned_line and used + len(banned_line) + 1 <= max_chars
            else 0
        )
        entry_budget = max_chars - reserve

        for entry in entries:
            sig = entry.signature if entry.signature else ""
            ch_tag = ",".join(entry.chapters[:3])
            line = f"- {entry.module}.{entry.symbol}{sig} [{ch_tag}]"
            if len(line) > 220:
                line = line[:217] + "..."
            extra = len(line) + 1
            if used + extra > entry_budget:
                break
            lines.append(line)
            used += extra

        if reserve:
            lines.append(banned_line)
        return "\n".join(lines)[:max_chars]


def _fold_text(text: str) -> str:
    """Chuẩn hóa chữ thường và bỏ dấu tiếng Việt (kể cả đ/Đ)."""
    normalized = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D").lower()


def _chapter_from_path(path: Path) -> str:
    for part in path.parts:
        match = _CHAPTER_DIR_RE.match(part)
        if match:
            return f"ch{match.group(1)}"
    md_match = _CHAPTER_MD_RE.search(path.name)
    if md_match:
        return f"ch{md_match.group(1)}"
    if "shared" in path.parts:
        return "shared"
    return "guide"


def _format_signature(obj: Any) -> str:
    """Lấy chữ ký gọn nhẹ từ đối tượng thật trong `agentscope==2.0.13`."""
    try:
        if inspect.isclass(obj):
            if obj is object:
                return "()"
            sig = inspect.signature(obj)
        elif inspect.isroutine(obj) or callable(obj):
            sig = inspect.signature(obj)
        else:
            return ""
    except (TypeError, ValueError):
        return ""
    rendered = re.sub(r"\s+", " ", str(sig)).strip()
    if len(rendered) > 160:
        rendered = rendered[:157] + "..."
    return rendered


def _extract_doc_summary(obj: Any) -> str:
    doc = inspect.getdoc(obj)
    if not doc:
        return ""
    for line in doc.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:137] + "..." if len(cleaned) > 140 else cleaned
    return ""


def _resolve_agentscope_entry(
    module_name: str,
    symbol_name: str,
    chapters: list[str],
) -> ApiSymbolEntry | None:
    if not module_name.startswith("agentscope"):
        return None
    try:
        module = importlib.import_module(module_name)
        obj = getattr(module, symbol_name)
    except Exception:
        return None

    if inspect.isclass(obj):
        kind = "class"
    elif inspect.isroutine(obj) or callable(obj):
        kind = "function"
    elif inspect.ismodule(obj):
        kind = "module"
    else:
        kind = "symbol"

    return ApiSymbolEntry(
        module=module_name,
        symbol=symbol_name,
        signature=_format_signature(obj),
        chapters=sorted(set(chapters)),
        kind=kind,
        doc_summary=_extract_doc_summary(obj),
    )


def _should_skip_code_path(path: Path, rel_root: Path) -> bool:
    rel = path.relative_to(rel_root)
    if any(part in _SKIP_DIR_NAMES for part in rel.parts):
        return True
    if path.name.startswith("test_"):
        return True
    return False


def build_api_symbol_index(repo_root: Path | None = None) -> ApiSymbolIndex:
    """Quét AST `code/chapter01`–`code/chapter10` và giải chữ ký thật từ `agentscope==2.0.13`."""
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    code_dir = root / "code"

    symbol_chapters: dict[tuple[str, str], set[str]] = {}
    course_patterns: dict[str, list[str]] = {}

    for module_name, symbol_name, seed_chapters in _SEED_AGENTSCOPE_SYMBOLS:
        symbol_chapters.setdefault((module_name, symbol_name), set()).update(seed_chapters)

    if code_dir.is_dir():
        chapter_dirs = sorted(
            p for p in code_dir.iterdir() if p.is_dir() and _CHAPTER_DIR_RE.match(p.name)
        )
        for ch_dir in chapter_dirs:
            chapter_tag = f"ch{_CHAPTER_DIR_RE.match(ch_dir.name).group(1)}"  # type: ignore[union-attr]
            for py_file in sorted(ch_dir.rglob("*.py")):
                if _should_skip_code_path(py_file, code_dir):
                    continue
                try:
                    source = py_file.read_text(encoding="utf-8")
                    tree = ast.parse(source, filename=str(py_file))
                except (OSError, SyntaxError, UnicodeDecodeError):
                    continue

                rel_posix = py_file.relative_to(root).as_posix()
                exported_defs: list[str] = []
                for node in tree.body:
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        if not node.name.startswith("_"):
                            exported_defs.append(node.name)
                if exported_defs:
                    course_patterns[rel_posix] = exported_defs

                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        if node.level > 0 or not node.module:
                            continue
                        if node.module == "agentscope" or node.module.startswith("agentscope."):
                            for alias in node.names:
                                if alias.name == "*":
                                    continue
                                symbol_chapters.setdefault(
                                    (node.module, alias.name), set()
                                ).add(chapter_tag)
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.startswith("agentscope."):
                                mod_part, sym_part = alias.name.rsplit(".", 1)
                                symbol_chapters.setdefault(
                                    (mod_part, sym_part), set()
                                ).add(chapter_tag)

    agentscope_api: dict[str, ApiSymbolEntry] = {}
    for (module_name, symbol_name), ch_set in sorted(symbol_chapters.items()):
        entry = _resolve_agentscope_entry(module_name, symbol_name, sorted(ch_set))
        if entry is not None:
            agentscope_api[f"{entry.module}.{entry.symbol}"] = entry

    return ApiSymbolIndex(
        agentscope_api=agentscope_api,
        course_patterns=course_patterns,
        banned_apis=sorted(BANNED_LEGACY_APIS),
    )


def detect_relevant_chapters(request_text: str) -> list[str]:
    """Xác định các chương liên quan nhất (`ch01`..`ch10`) từ mô tả bài toán tiếng Việt/Anh."""
    folded = _fold_text(request_text)
    if not folded.strip():
        return ["ch01", "ch02"]

    scores: dict[str, int] = {}
    for chapter, keywords in _CHAPTER_KEYWORDS.items():
        score = 0
        for phrase, weight in keywords:
            if " " in phrase or "-" in phrase or "." in phrase:
                if phrase in folded:
                    score += weight
            else:
                if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", folded):
                    score += weight
        if score > 0:
            scores[chapter] = score

    if not scores:
        return ["ch01", "ch02"]

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [chapter for chapter, _ in ranked]


def _split_lines_by_chars(
    lines: list[str],
    *,
    base_line: int,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[tuple[int, int, str]]:
    """Chia danh sách dòng thành các khối ≤ `max_chars` và bảo toàn số dòng 1-based."""
    if not lines:
        return []
    blocks: list[tuple[int, int, str]] = []
    start_idx = 0
    acc_chars = 0
    for idx, line in enumerate(lines):
        line_len = len(line) + 1
        if idx > start_idx and acc_chars + line_len > max_chars:
            text = "\n".join(lines[start_idx:idx]).strip()
            if text:
                blocks.append((base_line + start_idx, base_line + idx - 1, text))
            start_idx = idx
            acc_chars = 0
        acc_chars += line_len

    tail_text = "\n".join(lines[start_idx:]).strip()
    if tail_text:
        blocks.append((base_line + start_idx, base_line + len(lines) - 1, tail_text))
    return blocks


def _chunk_markdown(
    rel_path: str,
    chapter: str,
    content: str,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[CourseChunk]:
    lines = content.splitlines()
    if not lines:
        return []

    sections: list[tuple[str, int, list[str]]] = []
    current_title = Path(rel_path).stem
    current_start = 1
    current_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for lineno, line in enumerate(lines, start=1):
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False

        if not in_fence:
            h2_h3 = _MD_HEADING_RE.match(line)
            if h2_h3:
                if any(item.strip() for item in current_lines):
                    sections.append((current_title, current_start, current_lines))
                current_title = h2_h3.group(2).strip()
                current_start = lineno
                current_lines = [line]
                continue
            h1 = _MD_TITLE_RE.match(line)
            if h1 and not any(item.strip() for item in current_lines):
                current_title = h1.group(1).strip()

        current_lines.append(line)

    if any(item.strip() for item in current_lines):
        sections.append((current_title, current_start, current_lines))

    chunks: list[CourseChunk] = []
    chunk_seq = 0
    for title, start_line, sec_lines in sections:
        for blk_start, blk_end, blk_text in _split_lines_by_chars(
            sec_lines, base_line=start_line, max_chars=max_chars
        ):
            chunk_seq += 1
            digest = hashlib.sha1(
                f"{rel_path}:{blk_start}:{blk_end}:{chunk_seq}".encode("utf-8")
            ).hexdigest()[:12]
            chunks.append(
                CourseChunk(
                    chunk_id=f"{chapter}_{digest}",
                    source_path=rel_path,
                    chapter=chapter,
                    section_title=title[:120],
                    line_start=blk_start,
                    line_end=blk_end,
                    kind="doc",
                    text=blk_text,
                )
            )
    return chunks


def _chunk_python(
    rel_path: str,
    chapter: str,
    content: str,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[CourseChunk]:
    lines = content.splitlines()
    if not lines:
        return []

    spans: list[tuple[str, int, int]] = []
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        tree = None

    if tree is not None:
        cursor = 1
        for node in tree.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            start_line = min(
                [node.lineno] + [dec.lineno for dec in node.decorator_list]
            )
            end_line = node.end_lineno or node.lineno
            if start_line > cursor:
                gap_lines = lines[cursor - 1 : start_line - 1]
                if any(item.strip() for item in gap_lines):
                    title = "module_header" if cursor == 1 else "module_body"
                    spans.append((title, cursor, start_line - 1))
            prefix = "class" if isinstance(node, ast.ClassDef) else "def"
            spans.append((f"{prefix} {node.name}", start_line, end_line))
            cursor = end_line + 1

        if cursor <= len(lines):
            tail_lines = lines[cursor - 1 :]
            if any(item.strip() for item in tail_lines):
                title = "module_body" if spans else Path(rel_path).stem
                spans.append((title, cursor, len(lines)))
    else:
        spans.append((Path(rel_path).stem, 1, len(lines)))

    chunks: list[CourseChunk] = []
    chunk_seq = 0
    for title, start_line, end_line in spans:
        slice_lines = lines[start_line - 1 : end_line]
        for blk_start, blk_end, blk_text in _split_lines_by_chars(
            slice_lines, base_line=start_line, max_chars=max_chars
        ):
            chunk_seq += 1
            digest = hashlib.sha1(
                f"{rel_path}:{blk_start}:{blk_end}:{chunk_seq}".encode("utf-8")
            ).hexdigest()[:12]
            chunks.append(
                CourseChunk(
                    chunk_id=f"{chapter}_{digest}",
                    source_path=rel_path,
                    chapter=chapter,
                    section_title=title[:120],
                    line_start=blk_start,
                    line_end=blk_end,
                    kind="code",
                    text=blk_text,
                )
            )
    return chunks


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _is_secret_env_path(path: Path) -> bool:
    for part in path.parts:
        low = part.lower()
        if low == ".env" or low.startswith(".env."):
            return True
    return False


class CourseIndexer:
    """Bộ lập chỉ mục Hybrid RAG (`ZvecStore` ∪ BM25 + RRF) và `read_excerpt` an toàn."""

    def __init__(
        self,
        repo_root: Path = REPO_ROOT,
        index_dir: Path | None = None,
        embedding_model: EmbeddingModelBase | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.index_dir = (
            Path(index_dir).resolve()
            if index_dir is not None
            else DEFAULT_INDEX_DIR.resolve()
        )
        self._embedding_model = embedding_model
        self._chunks: list[CourseChunk] | None = None
        self._chunk_by_id: dict[str, CourseChunk] = {}
        self._symbol_index: ApiSymbolIndex | None = None
        self._dense_fallback_vectors: list[list[float]] | None = None
        self._backend_mode: Literal["zvec", "memory_fallback"] = "zvec"

    @property
    def chunks_path(self) -> Path:
        return self.index_dir / "chunks.json"

    @property
    def symbols_path(self) -> Path:
        return self.index_dir / "symbols.json"

    @property
    def zvec_dir(self) -> Path:
        return self.index_dir / "zvec_db"

    @property
    def fallback_vectors_path(self) -> Path:
        return self.index_dir / "dense_fallback.json"

    def _get_embedding_model(self) -> EmbeddingModelBase:
        if self._embedding_model is None:
            self._embedding_model = LocalEmbeddingModel()
        return self._embedding_model

    def _collect_corpus_files(self) -> list[tuple[Path, str, Literal["doc", "code"]]]:
        collected: list[tuple[Path, str, Literal["doc", "code"]]] = []

        readme = self.repo_root / "README.md"
        if readme.is_file():
            collected.append((readme, "guide", "doc"))

        for rel_dir in ("docs/guide", "docs/part01", "docs/part02"):
            folder = self.repo_root / rel_dir
            if not folder.is_dir():
                continue
            for md_file in sorted(folder.glob("*.md")):
                if md_file.is_file():
                    collected.append((md_file, _chapter_from_path(md_file), "doc"))

        code_root = self.repo_root / "code"
        if code_root.is_dir():
            source_dirs = sorted(
                p
                for p in code_root.iterdir()
                if p.is_dir() and (_CHAPTER_DIR_RE.match(p.name) or p.name == "shared")
            )
            for src_dir in source_dirs:
                for py_file in sorted(src_dir.rglob("*.py")):
                    if _should_skip_code_path(py_file, code_root):
                        continue
                    if py_file.is_file():
                        collected.append((py_file, _chapter_from_path(py_file), "code"))

        return collected

    def _compute_fingerprint(
        self,
        corpus_files: list[tuple[Path, str, Literal["doc", "code"]]],
        embed_model: EmbeddingModelBase,
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(f"{embed_model.model}:{embed_model.dimensions}\n".encode("utf-8"))
        for file_path, chapter, kind in corpus_files:
            rel_posix = file_path.relative_to(self.repo_root).as_posix()
            stat = file_path.stat()
            hasher.update(
                f"{rel_posix}|{chapter}|{kind}|{stat.st_size}|{stat.st_mtime_ns}\n".encode(
                    "utf-8"
                )
            )
        return hasher.hexdigest()

    def _build_chunks(
        self,
        corpus_files: list[tuple[Path, str, Literal["doc", "code"]]],
    ) -> list[CourseChunk]:
        all_chunks: list[CourseChunk] = []
        for file_path, chapter, kind in corpus_files:
            try:
                content = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel_posix = file_path.relative_to(self.repo_root).as_posix()
            if kind == "doc":
                all_chunks.extend(_chunk_markdown(rel_posix, chapter, content))
            else:
                all_chunks.extend(_chunk_python(rel_posix, chapter, content))
        return all_chunks

    def _load_chunks_cache(self) -> tuple[dict[str, Any], list[CourseChunk]] | None:
        if not self.chunks_path.is_file():
            return None
        try:
            payload = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            chunks = [CourseChunk(**item) for item in payload.get("chunks", [])]
            return payload, chunks
        except (OSError, json.JSONDecodeError, TypeError, KeyError):
            return None

    def _set_chunks(self, chunks: list[CourseChunk]) -> None:
        self._chunks = chunks
        self._chunk_by_id = {ch.chunk_id: ch for ch in chunks}

    async def _embed_all(
        self,
        embed_model: EmbeddingModelBase,
        texts: list[str],
        *,
        batch_size: int = 64,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = await embed_model(batch)
            vectors.extend([[float(v) for v in vec] for vec in resp.embeddings])
        return vectors

    async def _write_zvec(
        self,
        chunks: list[CourseChunk],
        embed_model: EmbeddingModelBase,
    ) -> None:
        self.zvec_dir.mkdir(parents=True, exist_ok=True)
        store = ZvecStore(path=str(self.zvec_dir), metric_type="COSINE")
        await store.__aenter__()
        try:
            if await store.has_collection(DEFAULT_COLLECTION_NAME):
                await store.delete_collection(DEFAULT_COLLECTION_NAME)
            kb = KnowledgeBase(
                name="how-agentic-course",
                description="Hybrid RAG corpus cho docs/ và code/ của how-agentic-agentscope",
                embedding_model=embed_model,
                vector_store=store,
                collection=DEFAULT_COLLECTION_NAME,
            )

            grouped: dict[str, list[CourseChunk]] = {}
            for chunk in chunks:
                grouped.setdefault(chunk.source_path, []).append(chunk)

            for source_path, file_chunks in grouped.items():
                doc_id = f"doc_{hashlib.sha1(source_path.encode('utf-8')).hexdigest()[:16]}"
                total = len(file_chunks)
                ag_chunks = [
                    Chunk(
                        content=TextBlock(text=ch.searchable_text()),
                        source=ch.source_path,
                        chunk_index=idx,
                        total_chunks=total,
                        metadata={
                            "chunk_id": ch.chunk_id,
                            "source_path": ch.source_path,
                            "chapter": ch.chapter,
                            "section_title": ch.section_title,
                            "line_start": ch.line_start,
                            "line_end": ch.line_end,
                            "kind": ch.kind,
                        },
                    )
                    for idx, ch in enumerate(file_chunks)
                ]
                await kb.insert_document(
                    ag_chunks,
                    document_id=doc_id,
                    document_metadata={"source_path": source_path},
                )
            await kb.ensure_collection()
        finally:
            await store.__aexit__(None, None, None)

    async def build(self, *, force: bool = False) -> dict[str, Any]:
        """Xây dựng hoặc tái sử dụng chỉ mục Hybrid RAG và `ApiSymbolIndex`."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        embed_model = self._get_embedding_model()
        corpus_files = self._collect_corpus_files()
        fingerprint = self._compute_fingerprint(corpus_files, embed_model)

        if not force:
            cached = self._load_chunks_cache()
            if cached is not None:
                meta, cached_chunks = cached
                cached_backend = meta.get("backend_mode", "zvec")
                store_ready = (
                    (self.zvec_dir.is_dir() and any(self.zvec_dir.iterdir()))
                    if cached_backend == "zvec"
                    else self.fallback_vectors_path.is_file()
                )
                if (
                    meta.get("fingerprint") == fingerprint
                    and store_ready
                    and self.symbols_path.is_file()
                ):
                    try:
                        self._symbol_index = ApiSymbolIndex.load(self.symbols_path)
                    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
                        logger.warning(
                            "Không thể đọc symbols cache tại %s (%s); sẽ dựng lại chỉ mục.",
                            self.symbols_path,
                            exc,
                        )
                    else:
                        self._set_chunks(cached_chunks)
                        self._backend_mode = cached_backend
                        return {
                            "rebuilt": False,
                            "files_indexed": int(meta.get("files_indexed", len(corpus_files))),
                            "total_chunks": len(cached_chunks),
                            "backend_mode": self._backend_mode,
                            "symbols_indexed": len(self._symbol_index.agentscope_api),
                        }

        chunks = self._build_chunks(corpus_files)
        symbol_index = build_api_symbol_index(self.repo_root)
        symbol_index.save(self.symbols_path)
        self._symbol_index = symbol_index
        self._set_chunks(chunks)

        backend_mode: Literal["zvec", "memory_fallback"] = "zvec"
        if chunks:
            try:
                await self._write_zvec(chunks, embed_model)
                self._dense_fallback_vectors = None
                self.fallback_vectors_path.unlink(missing_ok=True)
            except Exception as exc:
                logger.warning(
                    "ZvecStore không khả dụng tại %s (%s); chuyển sang fallback cosine + BM25.",
                    self.zvec_dir,
                    exc,
                )
                backend_mode = "memory_fallback"
                vectors = await self._embed_all(
                    embed_model, [ch.searchable_text() for ch in chunks]
                )
                self._dense_fallback_vectors = vectors
                self.fallback_vectors_path.write_text(
                    json.dumps(vectors),
                    encoding="utf-8",
                )

        self._backend_mode = backend_mode
        cache_payload = {
            "fingerprint": fingerprint,
            "files_indexed": len(corpus_files),
            "total_chunks": len(chunks),
            "embedding_model": embed_model.model,
            "dimensions": embed_model.dimensions,
            "backend_mode": backend_mode,
            "chunks": [asdict(ch) for ch in chunks],
        }
        self.chunks_path.write_text(
            json.dumps(cache_payload, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "rebuilt": True,
            "files_indexed": len(corpus_files),
            "total_chunks": len(chunks),
            "backend_mode": backend_mode,
            "symbols_indexed": len(symbol_index.agentscope_api),
        }

    def _ensure_chunks_loaded(self) -> list[CourseChunk]:
        if self._chunks is not None:
            return self._chunks
        cached = self._load_chunks_cache()
        if cached is not None:
            meta, chunks = cached
            self._backend_mode = meta.get("backend_mode", "zvec")
            self._set_chunks(chunks)
            return chunks
        return []

    async def _search_dense(
        self,
        query: str,
        *,
        pool_k: int,
        chapter: str | None = None,
        kind: str | None = None,
    ) -> list[str]:
        chunks = self._ensure_chunks_loaded()
        if not chunks:
            return []
        embed_model = self._get_embedding_model()

        if self._backend_mode == "zvec" and self.zvec_dir.is_dir():
            store = ZvecStore(path=str(self.zvec_dir), metric_type="COSINE")
            try:
                await store.__aenter__()
                if await store.has_collection(DEFAULT_COLLECTION_NAME):
                    kb = KnowledgeBase(
                        name="how-agentic-course",
                        description="Hybrid RAG corpus cho docs/ và code/",
                        embedding_model=embed_model,
                        vector_store=store,
                        collection=DEFAULT_COLLECTION_NAME,
                    )
                    fetch_k = pool_k * 5 if (chapter or kind) else pool_k
                    results: list[VectorSearchResult] = await kb.search(
                        [query], top_k=min(fetch_k, len(chunks))
                    )
                    ranked_ids: list[str] = []
                    for res in results:
                        cid = str(res.chunk.metadata.get("chunk_id", ""))
                        ch = self._chunk_by_id.get(cid)
                        if ch is None:
                            continue
                        if chapter and ch.chapter != chapter:
                            continue
                        if kind and ch.kind != kind:
                            continue
                        ranked_ids.append(cid)
                        if len(ranked_ids) >= pool_k:
                            break
                    return ranked_ids
            except Exception as exc:
                logger.warning(
                    "Lỗi truy vấn ZvecStore (%s); thử fallback cosine nếu có.",
                    exc,
                )
            finally:
                try:
                    await store.__aexit__(None, None, None)
                except Exception:
                    pass

        if self._dense_fallback_vectors is None and self.fallback_vectors_path.is_file():
            self._dense_fallback_vectors = json.loads(
                self.fallback_vectors_path.read_text(encoding="utf-8")
            )
        if not self._dense_fallback_vectors or len(self._dense_fallback_vectors) != len(chunks):
            return []

        q_resp = await embed_model([query])
        q_vec = [float(v) for v in q_resp.embeddings[0]]
        scored: list[tuple[float, str]] = []
        for ch, vec in zip(chunks, self._dense_fallback_vectors):
            if chapter and ch.chapter != chapter:
                continue
            if kind and ch.kind != kind:
                continue
            scored.append((_cosine_similarity(q_vec, vec), ch.chunk_id))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [cid for _, cid in scored[:pool_k]]

    async def search_hybrid(
        self,
        query: str,
        *,
        chapter: str | None = None,
        kind: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Tìm kiếm lai union (dense `ZvecStore` ∪ BM25) hợp hạng bằng RRF (`k=60`)."""
        if top_k <= 0 or not query.strip():
            return []
        if self._chunks is None and not self.chunks_path.is_file():
            await self.build(force=False)
        chunks = self._ensure_chunks_loaded()
        if not chunks:
            return []

        filtered_chunks = [
            ch
            for ch in chunks
            if (chapter is None or ch.chapter == chapter)
            and (kind is None or ch.kind == kind)
        ]
        if not filtered_chunks:
            return []

        pool_k = max(top_k * 4, 20)
        dense_ids = await self._search_dense(
            query, pool_k=pool_k, chapter=chapter, kind=kind
        )

        bm25_scores = compute_bm25_scores(
            query, [ch.searchable_text() for ch in filtered_chunks]
        )
        bm25_pairs = [
            (score, ch.chunk_id)
            for ch, score in zip(filtered_chunks, bm25_scores)
            if score > 0.0
        ]
        bm25_pairs.sort(key=lambda item: item[0], reverse=True)
        bm25_ids = [cid for _, cid in bm25_pairs[:pool_k]]

        rrf_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        bm25_ranks: dict[str, int] = {}
        for rank, cid in enumerate(dense_ids, start=1):
            if cid not in dense_ranks:
                dense_ranks[cid] = rank
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (DEFAULT_RRF_K + rank)
        for rank, cid in enumerate(bm25_ids, start=1):
            if cid not in bm25_ranks:
                bm25_ranks[cid] = rank
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (DEFAULT_RRF_K + rank)

        ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for cid, score in ordered:
            ch = self._chunk_by_id[cid]
            results.append(
                {
                    "chunk_id": ch.chunk_id,
                    "source_path": ch.source_path,
                    "chapter": ch.chapter,
                    "section_title": ch.section_title,
                    "line_start": ch.line_start,
                    "line_end": ch.line_end,
                    "kind": ch.kind,
                    "score": round(score, 6),
                    "dense_rank": dense_ranks.get(cid),
                    "bm25_rank": bm25_ranks.get(cid),
                    "text": ch.text,
                }
            )
        return results

    def read_excerpt(
        self,
        rel_path: str,
        *,
        start_line: int = 1,
        end_line: int = 120,
    ) -> str:
        """Đọc trích đoạn an toàn, khóa chặt đường dẫn bên trong `docs/` hoặc `code/`."""
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ValueError("rel_path must be a non-empty relative path.")
        if "\x00" in rel_path:
            raise ValueError("Null bytes are not allowed in rel_path.")
        if start_line < 1 or end_line < start_line:
            raise ValueError(
                f"Invalid line range: start_line={start_line}, end_line={end_line}."
            )

        normalized_input = rel_path.replace("\\", "/")
        raw_path = Path(normalized_input)
        if raw_path.is_absolute() or ".." in raw_path.parts:
            raise ValueError(f"Path traversal or absolute path blocked: {rel_path!r}")
        if _is_secret_env_path(raw_path):
            raise ValueError(f"Access to environment files is blocked: {rel_path!r}")

        allowed_roots = (
            (self.repo_root / "docs").resolve(),
            (self.repo_root / "code").resolve(),
        )
        candidate = self.repo_root / raw_path
        try:
            resolved = candidate.resolve(strict=False)
        except OSError as exc:
            raise ValueError(f"Unable to resolve path {rel_path!r}: {exc}") from exc

        if _is_secret_env_path(resolved):
            raise ValueError(f"Resolved path targets a blocked env file: {rel_path!r}")
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise ValueError(
                f"Path escapes allowed docs/ and code/ directories: {rel_path!r}"
            )
        if not resolved.is_file():
            raise ValueError(f"File not found inside docs/ or code/: {rel_path!r}")

        raw_bytes = resolved.read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8: {rel_path!r}") from exc

        lines = text.splitlines()
        rel_display = resolved.relative_to(self.repo_root).as_posix()
        if not lines or start_line > len(lines):
            return f"{rel_display}:0-0\n" if not lines else f"{rel_display}:{start_line}-{start_line}\n"
        capped_end = min(end_line, start_line + MAX_EXCERPT_LINES - 1, len(lines))
        selected = lines[start_line - 1 : capped_end]
        header = f"{rel_display}:{start_line}-{capped_end}"
        body = "\n".join(
            f"{lineno}: {line}"
            for lineno, line in enumerate(selected, start=start_line)
        )
        return f"{header}\n{body}"

    def get_symbol_index(self) -> ApiSymbolIndex:
        """Trả `ApiSymbolIndex` từ bộ nhớ, tệp cache `symbols.json` hoặc quét AST trực tiếp."""
        if self._symbol_index is not None:
            return self._symbol_index
        if self.symbols_path.is_file():
            try:
                self._symbol_index = ApiSymbolIndex.load(self.symbols_path)
                return self._symbol_index
            except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
                logger.warning(
                    "Không thể đọc symbols cache tại %s (%s); quét lại AST trực tiếp.",
                    self.symbols_path,
                    exc,
                )
        self._symbol_index = build_api_symbol_index(self.repo_root)
        return self._symbol_index
