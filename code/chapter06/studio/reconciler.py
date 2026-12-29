"""Kiểm tra đồng bộ (reconciliation) giữa tài liệu Markdown và mã Python thực thi được."""

from __future__ import annotations

import ast
import builtins
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

_MAX_SUBPROCESS_CPU_SEC = 5
_MAX_SUBPROCESS_MEMORY_BYTES = 512 * 1024 * 1024

_BUILTIN_NAMES = frozenset(dir(builtins))
_STDLIB_OWNERS = frozenset(
    {
        "asyncio",
        "time",
        "math",
        "os",
        "sys",
        "json",
        "re",
        "pathlib",
        "logging",
        "typing",
        "collections",
        "functools",
        "itertools",
        "dataclasses",
        "datetime",
        "decimal",
        "hashlib",
        "threading",
        "contextlib",
    }
)
_STDLIB_CALL_NAMES = frozenset(
    {"run", "sleep", "monotonic", "perf_counter", "print", "append", "items", "get"}
)
_CODE_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)\n?\s*```", re.DOTALL | re.IGNORECASE)
_BACKTICK_CALL_RE = re.compile(r"`(?:([A-Za-z_][A-Za-z0-9_]*)\.)?([A-Za-z_][A-Za-z0-9_]*)\s*\([^`]*\)`")
_PROSE_SYMBOL_RE = re.compile(
    r"(?:hàm|phương\s+thức|lớp|function|method|class)\s+`([A-Za-z_][A-Za-z0-9_]*)`",
    re.IGNORECASE,
)


def _sha256_file(path: Path) -> str:
    """Tính mã băm SHA-256 nội dung tệp để gắn báo cáo kiểm tra với đúng phiên bản."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_sanitized_env(work_dir: Path) -> dict[str, str]:
    """Tạo env tối thiểu cho subprocess chạy code chưa tin cậy, tránh rò rỉ API key."""
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(work_dir),
        "TMPDIR": str(work_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }


def _limit_subprocess_resources() -> None:
    """Giới hạn CPU và bộ nhớ ảo trên Linux/POSIX trước khi thực thi mã do LLM sinh."""
    if resource is None:
        return
    for limit_kind, target in (
        (resource.RLIMIT_CPU, _MAX_SUBPROCESS_CPU_SEC),
        (resource.RLIMIT_AS, _MAX_SUBPROCESS_MEMORY_BYTES),
    ):
        try:
            _, hard = resource.getrlimit(limit_kind)
            bounded = target if hard == resource.RLIM_INFINITY else min(target, hard)
            resource.setrlimit(limit_kind, (bounded, bounded))
        except (ValueError, OSError):
            continue


def _resolve_called_class(
    call_node: ast.Call,
    code_class_methods: dict[str, set[str]],
) -> str | None:
    """Xác định tên lớp đích của một lời gọi khởi tạo nếu nằm trong `code_class_methods`."""
    callee = call_node.func
    if isinstance(callee, ast.Name) and callee.id in code_class_methods:
        return callee.id
    if isinstance(callee, ast.Attribute) and callee.attr in code_class_methods:
        return callee.attr
    return None


def _extract_code_symbols(
    tree: ast.Module,
) -> tuple[set[str], dict[str, set[str]], set[str], set[str]]:
    """Trích xuất (top_level_public, class_methods, all_public_symbols, all_defined_symbols)."""
    top_level: set[str] = set()
    class_methods: dict[str, set[str]] = {}
    all_public: set[str] = set()
    all_defined: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            all_defined.add(node.name)
            if not node.name.startswith("_") and node.name != "main":
                top_level.add(node.name)
                all_public.add(node.name)
        elif isinstance(node, ast.ClassDef):
            all_defined.add(node.name)
            if not node.name.startswith("_"):
                top_level.add(node.name)
                all_public.add(node.name)
            methods: set[str] = set()
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    all_defined.add(item.name)
                    if not item.name.startswith("_"):
                        methods.add(item.name)
                        all_public.add(item.name)
            class_methods[node.name] = methods

    return top_level, class_methods, all_public, all_defined


def _collect_snippet_references(
    snippet: str,
    *,
    module_stem: str,
    code_top_level: set[str],
    code_class_methods: dict[str, set[str]],
    snippet_index: int,
) -> tuple[set[str], list[str]]:
    """Phân tích một đoạn code ```python``` trong tài liệu, trả (referenced_symbols, syntax_errors)."""
    refs: set[str] = set()
    errors: list[str] = []
    try:
        tree = ast.parse(snippet.strip())
    except SyntaxError as exc:
        errors.append(f"Snippet #{snippet_index} lỗi cú pháp dòng {exc.lineno}: {exc.msg}")
        return refs, errors

    local_defs: set[str] = set()
    external_imports: set[str] = set()
    instance_to_class: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local_defs.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                external_imports.add(bound)
        elif isinstance(node, ast.ImportFrom):
            mod_tail = (node.module or "").split(".")[-1]
            if node.module and (node.module == module_stem or mod_tail == module_stem):
                for alias in node.names:
                    if alias.name != "*":
                        refs.add(alias.name)
            else:
                for alias in node.names:
                    bound = alias.asname or alias.name
                    external_imports.add(bound)

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            cls_name = _resolve_called_class(node.value, code_class_methods)
            if cls_name:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        instance_to_class[target.id] = cls_name
        elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call):
            cls_name = _resolve_called_class(node.value, code_class_methods)
            if cls_name and isinstance(node.target, ast.Name):
                instance_to_class[node.target.id] = cls_name
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if isinstance(item.context_expr, ast.Call) and isinstance(item.optional_vars, ast.Name):
                    cls_name = _resolve_called_class(item.context_expr, code_class_methods)
                    if cls_name:
                        instance_to_class[item.optional_vars.id] = cls_name

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name not in _BUILTIN_NAMES and name not in local_defs and name not in external_imports:
                    refs.add(name)
            elif isinstance(node.func, ast.Attribute):
                owner = node.func.value
                attr = node.func.attr
                if isinstance(owner, ast.Name):
                    if owner.id in instance_to_class:
                        refs.add(attr)
                    elif owner.id in code_class_methods:
                        refs.add(attr)
                    elif owner.id == module_stem:
                        refs.add(attr)

    return refs, errors


def reconcile_artifacts(
    doc_path: Path,
    code_path: Path,
    *,
    run_code_check: bool = True,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Đối chiếu chéo tài liệu Markdown (`doc_path`) và mã Python (`code_path`).

    Bắt 4 loại sai lệch phổ biến khi nhiều agent giao nộp tách rời:
    1. Lỗi cú pháp trong `code_path`.
    2. Lỗi cú pháp trong đoạn mã ```` ```python ```` bên trong `doc_path`.
    3. Tên hàm/lớp/phương thức được `doc_path` gọi hoặc mô tả nhưng KHÔNG tồn tại trong `code_path`.
    4. `code_path` thất bại khi chạy thử độc lập (nếu `run_code_check=True`).
    """
    doc_path = Path(doc_path)
    code_path = Path(code_path)

    issues: list[str] = []
    syntax_errors: list[str] = []
    doc_snippet_errors: list[str] = []

    if not doc_path.is_file():
        issues.append(f"Thiếu tệp tài liệu: {doc_path}")
    if not code_path.is_file():
        issues.append(f"Thiếu tệp mã nguồn: {code_path}")
    if issues:
        return {
            "ok": False,
            "doc_path": str(doc_path),
            "code_path": str(code_path),
            "doc_sha256": _sha256_file(doc_path) if doc_path.is_file() else "",
            "code_sha256": _sha256_file(code_path) if code_path.is_file() else "",
            "code_symbols": [],
            "doc_referenced_symbols": [],
            "missing_in_code": [],
            "undocumented_symbols": [],
            "syntax_errors": syntax_errors,
            "doc_snippet_errors": doc_snippet_errors,
            "runtime_ok": None,
            "runtime_output": "",
            "issues": issues,
        }

    doc_text = doc_path.read_text(encoding="utf-8")
    code_text = code_path.read_text(encoding="utf-8")
    doc_sha256 = _sha256_file(doc_path)
    code_sha256 = _sha256_file(code_path)

    code_top_level: set[str] = set()
    code_class_methods: dict[str, set[str]] = {}
    code_public_symbols: set[str] = set()
    code_all_defined: set[str] = set()

    try:
        code_tree = ast.parse(code_text, filename=str(code_path))
        code_top_level, code_class_methods, code_public_symbols, code_all_defined = (
            _extract_code_symbols(code_tree)
        )
    except SyntaxError as exc:
        msg = f"{code_path.name} lỗi cú pháp dòng {exc.lineno}: {exc.msg}"
        syntax_errors.append(msg)
        issues.append(msg)

    referenced: set[str] = set()

    # 1. Phân tích các block ```python``` trong tài liệu.
    # Scope local_defs chỉ áp dụng bên trong chính snippet đó (_collect_snippet_references),
    # tuyệt đối không trừ toàn cục khỏi import module hay tham chiếu ở văn xuôi.
    snippets = _CODE_FENCE_RE.findall(doc_text)
    for idx, snippet in enumerate(snippets, start=1):
        refs, s_errs = _collect_snippet_references(
            snippet,
            module_stem=code_path.stem,
            code_top_level=code_top_level,
            code_class_methods=code_class_methods,
            snippet_index=idx,
        )
        referenced.update(refs)
        doc_snippet_errors.extend(s_errs)
        issues.extend(s_errs)

    # 2. Phân tích lời gọi dạng backtick `foo()` hoặc `obj.bar()` trong văn xuôi
    # Bỏ qua mọi lời gọi thuộc module chuẩn Python như `asyncio.Lock()`, `time.time()`.
    for match in _BACKTICK_CALL_RE.finditer(doc_text):
        owner, name = match.group(1), match.group(2)
        if owner in _STDLIB_OWNERS:
            continue
        if name in _BUILTIN_NAMES or name in _STDLIB_CALL_NAMES:
            continue
        referenced.add(name)

    # 3. Phân tích nhắc tên tường minh: "hàm `limit_calls`", "class `Foo`"
    for match in _PROSE_SYMBOL_RE.finditer(doc_text):
        name = match.group(1)
        if name not in _BUILTIN_NAMES and name not in _STDLIB_OWNERS:
            referenced.add(name)

    # Đối chiếu với mọi symbol thực sự tồn tại trong code_path (gồm helper nội bộ như `_refill`).
    missing_in_code = sorted(sym for sym in referenced if sym not in code_all_defined)
    if missing_in_code:
        issues.append(
            f"Tài liệu nhắc tới symbol không tồn tại trong {code_path.name}: {', '.join(missing_in_code)}"
        )

    # Dùng word-boundary để `try_acquire` không che lấp `acquire` bị thiếu tài liệu.
    undocumented = sorted(
        sym
        for sym in code_public_symbols
        if re.search(rf"\b{re.escape(sym)}\b", doc_text) is None
    )

    runtime_ok: bool | None = None
    runtime_output = ""
    if run_code_check and not syntax_errors:
        resolved_code = code_path.resolve()
        resolved_dir = resolved_code.parent
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(resolved_code)],
                cwd=str(resolved_dir),
                env=_build_sanitized_env(resolved_dir),
                preexec_fn=_limit_subprocess_resources if resource is not None else None,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            runtime_ok = proc.returncode == 0
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            runtime_output = combined[:1200]
            if not runtime_ok:
                issues.append(
                    f"{code_path.name} thoát mã {proc.returncode}: {runtime_output[:300]}"
                )
        except subprocess.TimeoutExpired:
            runtime_ok = False
            runtime_output = f"Quá thời gian chạy ({timeout_sec}s)"
            issues.append(f"{code_path.name} quá thời gian chạy ({timeout_sec}s)")

    ok = (
        not syntax_errors
        and not doc_snippet_errors
        and not missing_in_code
        and (runtime_ok is not False)
    )
    return {
        "ok": ok,
        "doc_path": str(doc_path),
        "code_path": str(code_path),
        "doc_sha256": doc_sha256,
        "code_sha256": code_sha256,
        "code_symbols": sorted(code_public_symbols),
        "doc_referenced_symbols": sorted(referenced),
        "missing_in_code": missing_in_code,
        "undocumented_symbols": undocumented,
        "syntax_errors": syntax_errors,
        "doc_snippet_errors": doc_snippet_errors,
        "runtime_ok": runtime_ok,
        "runtime_output": runtime_output,
        "issues": issues,
    }


def format_reconciliation_report(report: dict[str, Any]) -> str:
    """Định dạng kết quả reconcile_artifacts thành chuỗi ngắn gọn cho agent/người đọc."""
    status = "PASS" if report["ok"] else "FAIL"
    lines = [
        f"Reconciliation: {status}",
        f"- doc: {report['doc_path']} (sha256:{report['doc_sha256'][:12]})",
        f"- code: {report['code_path']} (sha256:{report['code_sha256'][:12]})",
        f"- code_symbols: {', '.join(report['code_symbols']) or '(trống)'}",
        f"- missing_in_code: {', '.join(report['missing_in_code']) or '(không có)'}",
        f"- undocumented_symbols: {', '.join(report['undocumented_symbols']) or '(không có)'}",
        f"- runtime_ok: {report['runtime_ok']}",
    ]
    if report["runtime_output"]:
        lines.append(f"- runtime_output: {report['runtime_output'][:200]}")
    if report["issues"]:
        lines.append("- issues:")
        for issue in report["issues"]:
            lines.append(f"  * {issue}")
    return "\n".join(lines)
