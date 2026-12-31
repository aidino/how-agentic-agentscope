"""Two-layer Standalone Verifier: AST/API/Reconcile + `bwrap --unshare-all` pytest."""

from __future__ import annotations

import ast
import asyncio
import difflib
import importlib
import importlib.util
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

from agentscope.workspace import BubblewrapBackend
from chapter06.studio.reconciler import reconcile_artifacts
from chapter10.workbench.sandbox import (
    create_safe_workspace,
    is_bubblewrap_available,
    sandbox_backend_context,
)

from final_project.consultant.config import REPO_ROOT
from final_project.consultant.indexer import ApiSymbolIndex, BANNED_LEGACY_APIS

REQUIRED_BLUEPRINT_FILES: tuple[str, ...] = (
    "BLUEPRINT.md",
    "agent.py",
    "tools.py",
    "test_offline.py",
)
FORBIDDEN_TOP_LEVEL_PACKAGES: frozenset[str] = frozenset(
    {"shared", "final_project", *(f"chapter{i:02d}" for i in range(1, 11))}
)

_MAX_SANDBOX_CPU_SEC = 15
_MAX_SANDBOX_AS_BYTES = 1024 * 1024 * 1024  # 1 GiB
_MAX_PYTEST_OUTPUT_CHARS = 6000
_SANDBOX_WORKDIR = "/workspace"
_SANDBOX_MINIMAL_PATH = "/usr/bin:/bin"

_ENV_PATH_CALL_NAMES = frozenset(
    {
        "open",
        "Path",
        "PurePath",
        "PosixPath",
        "WindowsPath",
        "join",
        "joinpath",
        "load_dotenv",
        "dotenv_values",
        "read_env_value",
    }
)
_ENV_KEYWORD_NAMES = frozenset({"env_file", "env_path", "dotenv_path", "file", "path"})
_UNSAFE_SHELL_FUNCS = frozenset({"system", "popen", "create_subprocess_shell"})
_SYMBOL_TOKEN_RE = re.compile(r"agentscope\.[A-Za-z0-9_.]+")

_SANDBOX_RUNNER_SCRIPT = (
    "import os, sys, pytest\n"
    "code_dir = os.path.realpath(sys.argv[1])\n"
    "work_dir = os.path.realpath(sys.argv[2])\n"
    "code_prefix = code_dir.rstrip(os.sep) + os.sep\n"
    "sys.path[:] = [\n"
    "    p for p in sys.path\n"
    "    if p and os.path.realpath(p) != code_dir\n"
    "    and not os.path.realpath(p).startswith(code_prefix)\n"
    "]\n"
    "if work_dir not in sys.path:\n"
    "    sys.path.insert(0, work_dir)\n"
    "os.chdir(work_dir)\n"
    "raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', '-o', 'addopts=', '-o', 'asyncio_default_fixture_loop_scope=function', '--noconftest', 'test_offline.py']))\n"
)

_CODE_FENCE_RE = re.compile(
    r"```(?:python|py)\s*\n(.*?)\n?\s*```",
    re.DOTALL | re.IGNORECASE,
)

__all__ = [
    "FORBIDDEN_TOP_LEVEL_PACKAGES",
    "REQUIRED_BLUEPRINT_FILES",
    "VerificationIssue",
    "VerificationReport",
    "verify_blueprint",
    "verify_blueprint_sandbox",
    "verify_blueprint_static",
]


@dataclass
class VerificationIssue:
    """Một lỗi hoặc vi phạm được phát hiện ở Layer 1 (static) hoặc Layer 2 (sandbox)."""

    layer: Literal["layer1_static", "layer2_sandbox"]
    file: str
    line: int | None
    code: str
    message: str
    hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationReport:
    """Báo cáo tổng hợp kết quả kiểm chứng hai lớp cho một blueprint Standalone."""

    ok: bool
    status: Literal["VERIFIED", "UNVERIFIED"]
    layer1_ok: bool
    layer2_ok: bool
    sandbox_mode: Literal["bwrap", "local_fallback"]
    issues: list[VerificationIssue]
    pytest_stdout: str
    pytest_returncode: int
    files_checked: list[str]
    reconcile_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "layer1_ok": self.layer1_ok,
            "layer2_ok": self.layer2_ok,
            "sandbox_mode": self.sandbox_mode,
            "issues": [issue.to_dict() for issue in self.issues],
            "pytest_stdout": self.pytest_stdout,
            "pytest_returncode": self.pytest_returncode,
            "files_checked": list(self.files_checked),
            "reconcile_summary": dict(self.reconcile_summary),
        }

    def format_compact_repair_prompt(
        self,
        symbol_index: ApiSymbolIndex,
        *,
        max_chars: int = 2200,
    ) -> str:
        """Định dạng prompt sửa lỗi gọn nhẹ (≤ `max_chars`) kèm chữ ký API 2.0.13 thật."""
        if self.ok or max_chars <= 0:
            return ""

        header = (
            f"Verification {self.status} "
            f"(layer1={'OK' if self.layer1_ok else 'FAIL'}, "
            f"layer2={'OK' if self.layer2_ok else 'FAIL'}, "
            f"sandbox={self.sandbox_mode}). Fix ONLY these issues:"
        )

        # Thu thập chữ ký thật của các biểu tượng agentscope==2.0.13 liên quan đến lỗi.
        sig_lines: list[str] = []
        seen_keys: set[str] = set()
        for issue in self.issues:
            if issue.code not in {"UNKNOWN_AGENTSCOPE_SYMBOL", "BANNED_LEGACY_API"}:
                continue
            if issue.hint and issue.hint.startswith("Use exact import: "):
                line = f"- {issue.hint}"
                if line not in sig_lines:
                    sig_lines.append(line)
                continue
            candidates = _suggest_agentscope_entries(issue.message, symbol_index, limit=2)
            for key, sig in candidates:
                if key not in seen_keys:
                    seen_keys.add(key)
                    line = f"- {key}{sig}"
                    sig_lines.append(line[:200] + "..." if len(line) > 203 else line)

        sig_block = ""
        if sig_lines:
            sig_block = "Verified agentscope==2.0.13 APIs:\n" + "\n".join(sig_lines[:6])

        # Đặt trước chỗ cho bảng chữ ký API thật để không bị cắt mất.
        reserve_sig = (
            len(sig_block) + 1
            if sig_block and len(header) + len(sig_block) + 2 <= max_chars
            else 0
        )
        issue_budget = max_chars - reserve_sig

        lines = [header]
        used = len(header)
        for issue in self.issues:
            loc = f"{issue.file}:{issue.line}" if issue.line is not None else issue.file
            entry = f"- [{issue.code}] {loc}: {issue.message}"
            if issue.hint and len(entry) + len(issue.hint) + 8 <= 280:
                entry = f"{entry} (Hint: {issue.hint})"
            if used + len(entry) + 1 > issue_budget:
                break
            lines.append(entry)
            used += len(entry) + 1

        if not self.layer2_ok and self.pytest_stdout and "Skipped Layer 2" not in self.pytest_stdout:
            prefix = "pytest_output:\n"
            remaining = min(1600, issue_budget - used - len(prefix) - 1)
            if remaining > 100:
                tail = self.pytest_stdout.strip()[-remaining:]
                pytest_line = f"{prefix}{tail}"
                lines.append(pytest_line)
                used += len(pytest_line) + 1

        if reserve_sig:
            lines.append(sig_block)

        return "\n".join(lines)[:max_chars]


def _banned_api_set(symbol_index: ApiSymbolIndex) -> set[str]:
    """Hợp nhất `BANNED_LEGACY_APIS` và `symbol_index.banned_apis`, bảo vệ `OpenAIChatFormatter`."""
    banned = set(BANNED_LEGACY_APIS) | set(symbol_index.banned_apis)
    banned.discard("OpenAIChatFormatter")
    banned.discard("agentscope.formatter.OpenAIChatFormatter")
    return banned


def _is_banned_module(module_name: str, banned: set[str]) -> str | None:
    for item in sorted(banned):
        if module_name == item or module_name.startswith(f"{item}."):
            return item
    return None


def _is_env_filename(value: str) -> bool:
    normalized = value.replace("\\", "/").strip()
    if not normalized:
        return False
    base = normalized.rsplit("/", 1)[-1].lower()
    return base == ".env" or base.startswith(".env.")


def _suggest_agentscope_entries(
    text: str,
    symbol_index: ApiSymbolIndex,
    *,
    limit: int = 3,
) -> list[tuple[str, str]]:
    """Tìm các chữ ký `agentscope.*` gần nhất cho symbol bị sai hoặc API cũ."""
    all_keys = sorted(symbol_index.agentscope_api.keys())
    if not all_keys:
        return []

    found_keys: list[str] = []
    for match in _SYMBOL_TOKEN_RE.findall(text):
        if "." in match:
            mod_part, sym_part = match.rsplit(".", 1)
            prefix_keys = [k for k in all_keys if k.startswith(f"{mod_part}.")]
            if prefix_keys:
                # Ưu tiên so khớp phần tên symbol trong cùng module (VD: AgentFakeXYZ -> Agent).
                by_sym = {k.rsplit(".", 1)[-1]: k for k in prefix_keys}
                sym_matches = difflib.get_close_matches(sym_part, list(by_sym.keys()), n=limit, cutoff=0.3)
                for sm in sym_matches:
                    key = by_sym[sm]
                    if key not in found_keys:
                        found_keys.append(key)
                for k in prefix_keys:
                    if sym_part.lower().startswith(k.rsplit(".", 1)[-1].lower()) and k not in found_keys:
                        found_keys.append(k)
            else:
                mod_matches = difflib.get_close_matches(match, all_keys, n=limit, cutoff=0.45)
                for mk in mod_matches:
                    if mk not in found_keys:
                        found_keys.append(mk)

    if len(found_keys) < limit:
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]+", text):
            if token in {"ReActAgent", "DialogAgent", "InMemoryMemory", "agentscope.agents"}:
                fallback_key = "agentscope.agent.Agent"
                if fallback_key in symbol_index.agentscope_api and fallback_key not in found_keys:
                    found_keys.append(fallback_key)
                continue
            for entry in symbol_index.lookup(token, limit=2):
                key = f"{entry.module}.{entry.symbol}"
                if key not in found_keys and len(found_keys) < limit:
                    found_keys.append(key)

    result: list[tuple[str, str]] = []
    for key in found_keys[:limit]:
        entry = symbol_index.agentscope_api[key]
        result.append((key, entry.signature))
    return result


def _find_exact_symbol_relocations(
    sym_part: str,
    symbol_index: ApiSymbolIndex,
) -> list[tuple[str, str]]:
    """Tìm các module `agentscope.*` khác xuất chính xác tên symbol `sym_part`."""
    matches = [
        (entry.module, entry.symbol)
        for entry in symbol_index.agentscope_api.values()
        if entry.symbol == sym_part
    ]
    # Ưu tiên module công khai (không có segment nội bộ `_foo`).
    matches.sort(key=lambda item: (any(p.startswith("_") for p in item[0].split(".")), len(item[0]), item[0]))
    deduped: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in matches:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def _hint_for_unknown_symbol(full_name: str, symbol_index: ApiSymbolIndex) -> str:
    if "." in full_name:
        _, sym_part = full_name.rsplit(".", 1)
        relocations = _find_exact_symbol_relocations(sym_part, symbol_index)
        if relocations:
            best_mod, best_sym = relocations[0]
            hint = f"Use exact import: from {best_mod} import {best_sym}"
            if len(relocations) > 1:
                alts = ", ".join(f"from {m} import {s}" for m, s in relocations[1:3])
                hint += f" (alternatives: {alts})"
            return hint

    suggestions = _suggest_agentscope_entries(full_name, symbol_index, limit=3)
    if not suggestions:
        return "Verify the module and symbol name against agentscope==2.0.13."
    formatted = ", ".join(f"{k}{sig}" if sig else k for k, sig in suggestions)
    return f"Closest valid agentscope==2.0.13 symbols: {formatted}"


def _extract_defs_and_imports(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Trích xuất tập mọi symbol định nghĩa cục bộ và tên import trong một tệp Python."""
    defined: set[str] = set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    imported.add(alias.asname or alias.name)
    return defined, imported


def _extract_module_namespace(tree: ast.Module) -> set[str]:
    """Trích xuất các tên xuất ở phạm vi module (defs, re-exports, gán top-level)."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _check_agentscope_module_and_symbol(
    rel_file: str,
    lineno: int,
    module_name: str,
    symbol_name: str | None,
    symbol_index: ApiSymbolIndex,
    issues: list[VerificationIssue],
) -> None:
    if symbol_name is None:
        # Import cả module: import agentscope.foo hoặc import agentscope.foo.Bar
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        if spec is not None:
            return
        if "." in module_name:
            parent_mod, leaf = module_name.rsplit(".", 1)
            if symbol_index.has_agentscope_symbol(parent_mod, leaf):
                return
            try:
                mod = importlib.import_module(parent_mod)
            except Exception:
                mod = None
            if mod is not None and hasattr(mod, leaf):
                return
        issues.append(
            VerificationIssue(
                layer="layer1_static",
                file=rel_file,
                line=lineno,
                code="UNKNOWN_AGENTSCOPE_SYMBOL",
                message=f"Unknown agentscope module or symbol '{module_name}'.",
                hint=_hint_for_unknown_symbol(module_name, symbol_index),
            )
        )
        return

    if symbol_name == "*":
        return
    if symbol_index.has_agentscope_symbol(module_name, symbol_name):
        return
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        issues.append(
            VerificationIssue(
                layer="layer1_static",
                file=rel_file,
                line=lineno,
                code="UNKNOWN_AGENTSCOPE_SYMBOL",
                message=f"Unknown agentscope module '{module_name}' (importing '{symbol_name}').",
                hint=_hint_for_unknown_symbol(f"{module_name}.{symbol_name}", symbol_index),
            )
        )
        return

    if hasattr(mod, symbol_name):
        return
    try:
        sub_spec = importlib.util.find_spec(f"{module_name}.{symbol_name}")
    except (ImportError, ModuleNotFoundError, ValueError):
        sub_spec = None
    if sub_spec is not None:
        return

    full_name = f"{module_name}.{symbol_name}"
    issues.append(
        VerificationIssue(
            layer="layer1_static",
            file=rel_file,
            line=lineno,
            code="UNKNOWN_AGENTSCOPE_SYMBOL",
            message=f"Symbol '{symbol_name}' does not exist in '{module_name}'.",
            hint=_hint_for_unknown_symbol(full_name, symbol_index),
        )
    )


def _check_ast_imports_and_safety(
    rel_file: str,
    tree: ast.Module,
    symbol_index: ApiSymbolIndex,
    issues: list[VerificationIssue],
) -> None:
    banned = _banned_api_set(symbol_index)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                top_pkg = name.split(".")[0]
                if top_pkg in FORBIDDEN_TOP_LEVEL_PACKAGES:
                    issues.append(
                        VerificationIssue(
                            layer="layer1_static",
                            file=rel_file,
                            line=node.lineno,
                            code="STANDALONE_VIOLATION",
                            message=f"Forbidden course-internal import '{name}'.",
                            hint="Exported blueprints must be standalone using only agentscope==2.0.13, stdlib, or PyPI.",
                        )
                    )
                    continue
                if top_pkg == "dotenv":
                    issues.append(
                        VerificationIssue(
                            layer="layer1_static",
                            file=rel_file,
                            line=node.lineno,
                            code="UNSAFE_CODE_PATTERN",
                            message=f"Importing '{name}' is blocked to prevent .env secret reads.",
                            hint="Inject model/credentials as arguments instead of reading .env files.",
                        )
                    )
                    continue
                banned_hit = _is_banned_module(name, banned)
                leaf = name.rsplit(".", 1)[-1]
                if banned_hit or leaf in banned:
                    bad = banned_hit or leaf
                    issues.append(
                        VerificationIssue(
                            layer="layer1_static",
                            file=rel_file,
                            line=node.lineno,
                            code="BANNED_LEGACY_API",
                            message=f"Legacy/banned AgentScope API '{bad}' used via 'import {name}'.",
                            hint=_hint_for_unknown_symbol(name, symbol_index),
                        )
                    )
                    continue
                if name == "agentscope" or name.startswith("agentscope."):
                    _check_agentscope_module_and_symbol(
                        rel_file, node.lineno, name, None, symbol_index, issues
                    )

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                continue
            mod = node.module
            top_pkg = mod.split(".")[0]
            if top_pkg in FORBIDDEN_TOP_LEVEL_PACKAGES:
                issues.append(
                    VerificationIssue(
                        layer="layer1_static",
                        file=rel_file,
                        line=node.lineno,
                        code="STANDALONE_VIOLATION",
                        message=f"Forbidden course-internal import from '{mod}'.",
                        hint="Exported blueprints must be standalone using only agentscope==2.0.13, stdlib, or PyPI.",
                    )
                )
                continue
            if top_pkg == "dotenv":
                issues.append(
                    VerificationIssue(
                        layer="layer1_static",
                        file=rel_file,
                        line=node.lineno,
                        code="UNSAFE_CODE_PATTERN",
                        message=f"Importing from '{mod}' is blocked to prevent .env secret reads.",
                        hint="Inject model/credentials as arguments instead of reading .env files.",
                    )
                )
                continue

            banned_mod = _is_banned_module(mod, banned)
            if banned_mod:
                issues.append(
                    VerificationIssue(
                        layer="layer1_static",
                        file=rel_file,
                        line=node.lineno,
                        code="BANNED_LEGACY_API",
                        message=f"Legacy/banned AgentScope module '{banned_mod}' used via 'from {mod} import ...'.",
                        hint=_hint_for_unknown_symbol(mod, symbol_index),
                    )
                )
                continue

            for alias in node.names:
                sym = alias.name
                full = f"{mod}.{sym}"
                if sym in banned or full in banned:
                    issues.append(
                        VerificationIssue(
                            layer="layer1_static",
                            file=rel_file,
                            line=node.lineno,
                            code="BANNED_LEGACY_API",
                            message=f"Legacy/banned AgentScope API '{sym}' imported from '{mod}'.",
                            hint=_hint_for_unknown_symbol(full, symbol_index),
                        )
                    )
                    continue
                if mod == "agentscope" or mod.startswith("agentscope."):
                    _check_agentscope_module_and_symbol(
                        rel_file, node.lineno, mod, sym, symbol_index, issues
                    )

        elif isinstance(node, ast.Call):
            callee_name = ""
            if isinstance(node.func, ast.Name):
                callee_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                callee_name = node.func.attr

            # Chặn shell=True / shell=1 (mọi giá trị hằng truthy) trên subprocess / lời gọi tương tự.
            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and bool(kw.value.value)
                ):
                    issues.append(
                        VerificationIssue(
                            layer="layer1_static",
                            file=rel_file,
                            line=node.lineno,
                            code="UNSAFE_CODE_PATTERN",
                            message=f"Unsafe 'shell={kw.value.value!r}' subprocess execution is blocked.",
                            hint="Pass an argument list with shell=False instead of invoking a shell.",
                        )
                    )
                if (
                    kw.arg in _ENV_KEYWORD_NAMES
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and _is_env_filename(kw.value.value)
                ):
                    issues.append(
                        VerificationIssue(
                            layer="layer1_static",
                            file=rel_file,
                            line=node.lineno,
                            code="UNSAFE_CODE_PATTERN",
                            message=f"Reading .env file via '{kw.arg}={kw.value.value!r}' is blocked.",
                            hint="Pass credentials explicitly via constructor parameters instead of reading .env.",
                        )
                    )

            if callee_name in _UNSAFE_SHELL_FUNCS:
                issues.append(
                    VerificationIssue(
                        layer="layer1_static",
                        file=rel_file,
                        line=node.lineno,
                        code="UNSAFE_CODE_PATTERN",
                        message=f"Unsafe shell call '{callee_name}()' is blocked.",
                        hint="Avoid os.system/os.popen/create_subprocess_shell; use safe argument lists.",
                    )
                )

            if callee_name in _ENV_PATH_CALL_NAMES:
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and _is_env_filename(arg.value)
                    ):
                        issues.append(
                            VerificationIssue(
                                layer="layer1_static",
                                file=rel_file,
                                line=node.lineno,
                                code="UNSAFE_CODE_PATTERN",
                                message=f"Direct access to .env file ({arg.value!r}) is blocked.",
                                hint="Do not read .env files in standalone blueprints; accept injected config/model.",
                            )
                        )
                        break

        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.right.value, str)
            and _is_env_filename(node.right.value)
        ):
            issues.append(
                VerificationIssue(
                    layer="layer1_static",
                    file=rel_file,
                    line=node.lineno,
                    code="UNSAFE_CODE_PATTERN",
                    message=f"Direct path join to .env file ({node.right.value!r}) is blocked.",
                    hint="Do not read .env files in standalone blueprints; accept injected config/model.",
                )
            )


def _check_doc_snippet_module_imports(
    doc_text: str,
    target_namespaces: dict[str, set[str]],
) -> list[str]:
    """Bắt các lệnh `from agent import foo` / `from tools import bar` sai trong `BLUEPRINT.md`."""
    missing: list[str] = []
    for snippet in _CODE_FENCE_RE.findall(doc_text):
        try:
            tree = ast.parse(snippet.strip())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module in target_namespaces:
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in target_namespaces[node.module]:
                            missing.append(f"{node.module}.{alias.name}")
    return sorted(set(missing))


def _reconcile_blueprint_doc(
    bp_dir: Path,
    parsed_trees: dict[str, ast.Module],
    symbol_index: ApiSymbolIndex,
    issues: list[VerificationIssue],
) -> dict[str, Any]:
    doc_path = bp_dir / "BLUEPRINT.md"
    if not doc_path.is_file() or doc_path.is_symlink():
        return {"ok": False, "reason": "missing_or_unsafe_blueprint_md"}

    targets = [name for name in ("agent.py", "tools.py") if name in parsed_trees]
    if not targets:
        return {"ok": False, "reason": "no_parsed_target_modules"}

    reports: dict[str, dict[str, Any]] = {}
    all_bp_defined: set[str] = set()
    all_bp_imported: set[str] = set()
    target_namespaces: dict[str, set[str]] = {}
    for filename, tree in parsed_trees.items():
        defined, imported = _extract_defs_and_imports(tree)
        all_bp_defined.update(defined)
        all_bp_imported.update(imported)
        if filename in targets:
            target_namespaces[Path(filename).stem] = _extract_module_namespace(tree)

    for target in targets:
        reports[target] = reconcile_artifacts(
            doc_path,
            bp_dir / target,
            run_code_check=False,
        )

    doc_snippet_errors = sorted(
        {err for rep in reports.values() for err in rep.get("doc_snippet_errors", [])}
    )
    for err in doc_snippet_errors:
        issues.append(
            VerificationIssue(
                layer="layer1_static",
                file="BLUEPRINT.md",
                line=None,
                code="DOC_CODE_MISMATCH",
                message=err,
                hint="Fix Python code block syntax in BLUEPRINT.md.",
            )
        )

    agentscope_names = {entry.symbol for entry in symbol_index.agentscope_api.values()}
    known_external = all_bp_defined | all_bp_imported | agentscope_names | set(sys.stdlib_module_names)

    missing_sets = [set(rep.get("missing_in_code", [])) for rep in reports.values()]
    intersected_missing = set.intersection(*missing_sets) if missing_sets else set()
    doc_text = doc_path.read_text(encoding="utf-8", errors="replace")
    explicit_missing = set(_check_doc_snippet_module_imports(doc_text, target_namespaces))

    missing_in_code = sorted((intersected_missing - known_external) | explicit_missing)
    if missing_in_code:
        issues.append(
            VerificationIssue(
                layer="layer1_static",
                file="BLUEPRINT.md",
                line=None,
                code="DOC_CODE_MISMATCH",
                message=(
                    "BLUEPRINT.md references symbols missing from agent.py/tools.py: "
                    + ", ".join(missing_in_code)
                ),
                hint="Align BLUEPRINT.md references with actual definitions in agent.py and tools.py.",
            )
        )

    undocumented = sorted(
        {
            sym
            for rep in reports.values()
            for sym in rep.get("undocumented_symbols", [])
            if re.search(rf"\b{re.escape(sym)}\b", doc_text) is None
        }
    )
    return {
        "ok": not doc_snippet_errors and not missing_in_code,
        "targets_checked": targets,
        "missing_in_code": missing_in_code,
        "undocumented_symbols": undocumented,
        "doc_snippet_errors": doc_snippet_errors,
    }


def verify_blueprint_static(
    blueprint_dir: Path,
    symbol_index: ApiSymbolIndex,
) -> tuple[bool, list[VerificationIssue], dict[str, Any]]:
    """Layer 1: Kiểm tra tệp bắt buộc, cú pháp AST, Standalone 1A, API 2.0.13, an toàn và đối chiếu Doc↔Code."""
    bp_dir = Path(blueprint_dir)
    issues: list[VerificationIssue] = []

    if not bp_dir.is_dir():
        issues.append(
            VerificationIssue(
                layer="layer1_static",
                file=str(bp_dir),
                line=None,
                code="MISSING_FILE",
                message=f"Blueprint directory does not exist: {bp_dir}",
                hint="Provide a valid blueprint directory containing BLUEPRINT.md, agent.py, tools.py, test_offline.py.",
            )
        )
        return False, issues, {"ok": False, "missing_required": list(REQUIRED_BLUEPRINT_FILES)}

    resolved_dir = bp_dir.resolve()
    files_to_scan_py: list[str] = []
    seen_py: set[str] = set()

    for req_name in REQUIRED_BLUEPRINT_FILES:
        candidate = bp_dir / req_name
        if candidate.is_symlink():
            issues.append(
                VerificationIssue(
                    layer="layer1_static",
                    file=req_name,
                    line=None,
                    code="UNSAFE_CODE_PATTERN",
                    message=f"Symlink file '{req_name}' is blocked inside blueprint directory.",
                    hint="Replace symlink with a regular file inside the blueprint directory.",
                )
            )
            continue
        if not candidate.is_file():
            issues.append(
                VerificationIssue(
                    layer="layer1_static",
                    file=req_name,
                    line=None,
                    code="MISSING_FILE",
                    message=f"Required blueprint file '{req_name}' is missing.",
                    hint=f"Create '{req_name}' inside the blueprint directory.",
                )
            )
            continue
        try:
            resolved_file = candidate.resolve()
            if not resolved_file.is_relative_to(resolved_dir):
                raise ValueError("outside blueprint directory")
        except (OSError, ValueError):
            issues.append(
                VerificationIssue(
                    layer="layer1_static",
                    file=req_name,
                    line=None,
                    code="UNSAFE_CODE_PATTERN",
                    message=f"File '{req_name}' resolves outside blueprint directory.",
                    hint="Keep all blueprint files strictly inside the output directory.",
                )
            )
            continue
        if req_name.endswith(".py"):
            files_to_scan_py.append(req_name)
            seen_py.add(req_name)

    for extra_py in sorted(bp_dir.glob("*.py")):
        if extra_py.name in seen_py:
            continue
        if extra_py.is_symlink():
            issues.append(
                VerificationIssue(
                    layer="layer1_static",
                    file=extra_py.name,
                    line=None,
                    code="UNSAFE_CODE_PATTERN",
                    message=f"Symlink file '{extra_py.name}' is blocked inside blueprint directory.",
                    hint="Replace symlink with a regular file.",
                )
            )
            continue
        if extra_py.is_file():
            files_to_scan_py.append(extra_py.name)
            seen_py.add(extra_py.name)

    parsed_trees: dict[str, ast.Module] = {}
    for rel_py in files_to_scan_py:
        py_path = bp_dir / rel_py
        try:
            source = py_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            issues.append(
                VerificationIssue(
                    layer="layer1_static",
                    file=rel_py,
                    line=None,
                    code="SYNTAX_ERROR",
                    message=f"Cannot decode UTF-8 file '{rel_py}': {exc}",
                    hint="Save Python source files as valid UTF-8.",
                )
            )
            continue
        try:
            tree = ast.parse(source, filename=rel_py)
        except SyntaxError as exc:
            issues.append(
                VerificationIssue(
                    layer="layer1_static",
                    file=rel_py,
                    line=exc.lineno,
                    code="SYNTAX_ERROR",
                    message=f"SyntaxError: {exc.msg}",
                    hint="Fix Python syntax error at the reported line.",
                )
            )
            continue
        parsed_trees[rel_py] = tree
        _check_ast_imports_and_safety(rel_py, tree, symbol_index, issues)

    reconcile_summary = _reconcile_blueprint_doc(
        bp_dir, parsed_trees, symbol_index, issues
    )
    return len(issues) == 0, issues, reconcile_summary


def _limit_sandbox_resources() -> None:
    """Giới hạn CPU (15s) và bộ nhớ ảo (1 GiB) cho tiến trình kiểm thử sandbox."""
    if resource is None:
        return
    for limit_kind, target in (
        (resource.RLIMIT_CPU, _MAX_SANDBOX_CPU_SEC),
        (resource.RLIMIT_AS, _MAX_SANDBOX_AS_BYTES),
    ):
        try:
            _, hard = resource.getrlimit(limit_kind)
            bounded = target if hard == resource.RLIM_INFINITY else min(target, hard)
            resource.setrlimit(limit_kind, (bounded, bounded))
        except (ValueError, OSError):
            continue


def _build_bwrap_pytest_argv(bp_real: Path) -> list[str]:
    venv_python = Path(sys.executable)
    venv_dir = venv_python.parent.parent
    resolved_python = venv_python.resolve()
    cpython_prefix = resolved_python.parents[1]
    repo_code_dir = (REPO_ROOT / "code").resolve()

    argv: list[str] = [
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/run",
        "--dir",
        "/var",
        "--tmpfs",
        "/var/tmp",
    ]

    if os.path.exists("/usr"):
        argv.extend(["--ro-bind", "/usr", "/usr"])

    argv.extend(["--dir", "/etc"])
    for etc_entry in (
        "/etc/ld.so.cache",
        "/etc/alternatives",
        "/etc/nsswitch.conf",
        "/etc/passwd",
        "/etc/group",
        "/etc/ssl",
        "/etc/pki",
        "/etc/ca-certificates",
    ):
        if os.path.exists(etc_entry):
            argv.extend(["--ro-bind", etc_entry, etc_entry])

    for sys_entry in ("/bin", "/sbin", "/lib", "/lib64"):
        if not os.path.exists(sys_entry):
            continue
        if os.path.islink(sys_entry):
            argv.extend(["--symlink", os.readlink(sys_entry), sys_entry])
        else:
            argv.extend(["--ro-bind", sys_entry, sys_entry])

    # Mount read-only CPython runtime và .venv; TUYỆT ĐỐI KHÔNG mount <repo>/code hay .env.
    if cpython_prefix.exists() and not cpython_prefix.is_relative_to(Path("/usr")):
        argv.extend(["--ro-bind", str(cpython_prefix), str(cpython_prefix)])
    # Bảo toàn symlink trung gian do uv tạo (vd: cpython-3.12-... -> cpython-3.12.15-...)
    # để .venv/bin/python và pyvenv.cfg phân giải được bên trong bwrap mà không mount thư mục cha.
    if venv_python.is_symlink():
        raw_target = Path(os.readlink(venv_python))
        if not raw_target.is_absolute():
            raw_target = venv_python.parent / raw_target
        cur = raw_target
        visited: set[Path] = set()
        while cur not in visited:
            visited.add(cur)
            if len(cur.parents) >= 2:
                link_prefix = cur.parents[1]
                if (
                    link_prefix != cpython_prefix
                    and link_prefix.is_symlink()
                    and not link_prefix.is_relative_to(Path("/usr"))
                ):
                    target_str = os.readlink(link_prefix)
                    argv.extend(["--symlink", target_str, str(link_prefix)])
                    next_prefix = Path(target_str)
                    if not next_prefix.is_absolute():
                        next_prefix = link_prefix.parent / next_prefix
                    if next_prefix.exists() and not next_prefix.is_relative_to(Path("/usr")):
                        resolved_next = next_prefix.resolve()
                        if resolved_next != cpython_prefix:
                            argv.extend(["--ro-bind", str(resolved_next), str(resolved_next)])
                    cur = next_prefix / cur.relative_to(link_prefix)
                    continue
            break
    if venv_dir.exists() and (venv_dir / "pyvenv.cfg").is_file():
        argv.extend(["--ro-bind", str(venv_dir), str(venv_dir)])

    argv.extend(
        [
            "--bind",
            str(bp_real),
            _SANDBOX_WORKDIR,
            "--chdir",
            _SANDBOX_WORKDIR,
            "--clearenv",
            "--setenv",
            "PATH",
            _SANDBOX_MINIMAL_PATH,
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "PYTHONNOUSERSITE",
            "1",
            "--",
            "/usr/bin/env",
            "-i",
            f"PATH={_SANDBOX_MINIMAL_PATH}",
            "HOME=/tmp",
            "TMPDIR=/tmp",
            "PYTHONDONTWRITEBYTECODE=1",
            "PYTHONNOUSERSITE=1",
            str(venv_python),
            "-I",
            "-c",
            _SANDBOX_RUNNER_SCRIPT,
            str(repo_code_dir),
            _SANDBOX_WORKDIR,
        ]
    )
    return argv


def _truncate_output(raw: str) -> str:
    cleaned = raw.strip()
    if len(cleaned) <= _MAX_PYTEST_OUTPUT_CHARS:
        return cleaned
    head = cleaned[:2000]
    tail = cleaned[-(_MAX_PYTEST_OUTPUT_CHARS - 2040) :]
    return f"{head}\n...[truncated]...\n{tail}"


async def _probe_bwrap_isolation(bp_real: Path) -> bool:
    """Xác nhận `BubblewrapBackend(..., share_net=False)` khởi chạy được `--unshare-all`."""
    try:
        ws = create_safe_workspace(bp_real, prefer_bubblewrap=True)
        async with sandbox_backend_context(ws, share_net=False) as backend:
            if not isinstance(backend, BubblewrapBackend):
                return False
            probe = await backend.exec_shell(["/bin/true"], timeout=5)
            return probe.exit_code == 0
    except Exception:
        return False


async def verify_blueprint_sandbox(
    blueprint_dir: Path,
    *,
    timeout_s: int = 20,
    prefer_bwrap: bool = True,
) -> tuple[bool, Literal["bwrap", "local_fallback"], str, int, list[VerificationIssue]]:
    """Layer 2: Chạy `test_offline.py` trong `bwrap --unshare-all` (hoặc `local_fallback` cô lập env/`sys.path`)."""
    bp_real = Path(blueprint_dir).resolve()
    test_file = Path(blueprint_dir) / "test_offline.py"
    mode: Literal["bwrap", "local_fallback"] = "local_fallback"

    if not bp_real.is_dir() or test_file.is_symlink() or not test_file.is_file():
        issue = VerificationIssue(
            layer="layer2_sandbox",
            file="test_offline.py",
            line=None,
            code="MISSING_FILE",
            message="Missing or unsafe test_offline.py for sandbox execution.",
            hint="Ensure test_offline.py is a regular file inside the blueprint directory.",
        )
        return False, mode, "", -1, [issue]

    use_bwrap = prefer_bwrap and is_bubblewrap_available() and await _probe_bwrap_isolation(bp_real)
    repo_code_dir = (REPO_ROOT / "code").resolve()
    fallback_tmp: tempfile.TemporaryDirectory[str] | None = None

    try:
        if use_bwrap:
            mode = "bwrap"
            cmd = _build_bwrap_pytest_argv(bp_real)
            proc_env: dict[str, str] = {}
            proc_cwd: str | None = None
        else:
            mode = "local_fallback"
            fallback_tmp = tempfile.TemporaryDirectory(prefix="fp-sandbox-fallback-")
            proc_env = {
                "PATH": _SANDBOX_MINIMAL_PATH,
                "HOME": fallback_tmp.name,
                "TMPDIR": fallback_tmp.name,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            }
            proc_cwd = str(bp_real)
            cmd = [
                "/usr/bin/env",
                "-i",
                f"PATH={_SANDBOX_MINIMAL_PATH}",
                f"HOME={fallback_tmp.name}",
                f"TMPDIR={fallback_tmp.name}",
                "PYTHONDONTWRITEBYTECODE=1",
                "PYTHONNOUSERSITE=1",
                str(Path(sys.executable)),
                "-I",
                "-c",
                _SANDBOX_RUNNER_SCRIPT,
                str(repo_code_dir),
                str(bp_real),
            ]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=proc_cwd,
            env=proc_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=_limit_sandbox_resources if resource is not None else None,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout_s,
            )
        except TimeoutError:
            proc.kill()
            await proc.wait()
            msg = f"Sandbox pytest execution timed out after {timeout_s}s."
            return (
                False,
                mode,
                msg,
                -1,
                [
                    VerificationIssue(
                        layer="layer2_sandbox",
                        file="test_offline.py",
                        line=None,
                        code="SANDBOX_TIMEOUT",
                        message=msg,
                        hint="Avoid blocking calls, network access, or slow loops in test_offline.py.",
                    )
                ],
            )

        stdout_text = stdout_b.decode("utf-8", errors="replace")
        stderr_text = stderr_b.decode("utf-8", errors="replace")
        combined = _truncate_output(f"{stdout_text}\n{stderr_text}")
        rc = int(proc.returncode if proc.returncode is not None else -1)

        if rc == 0:
            return True, mode, combined, 0, []

        summary_line = next(
            (ln.strip() for ln in reversed(combined.splitlines()) if ln.strip()),
            f"pytest exited with code {rc}",
        )
        return (
            False,
            mode,
            combined,
            rc,
            [
                VerificationIssue(
                    layer="layer2_sandbox",
                    file="test_offline.py",
                    line=None,
                    code="SANDBOX_TEST_FAILURE",
                    message=f"Standalone pytest failed (exit {rc}): {summary_line[:240]}",
                    hint="Inspect pytest output and fix failing imports, API signatures, or assertions.",
                )
            ],
        )
    finally:
        if fallback_tmp is not None:
            fallback_tmp.cleanup()


async def verify_blueprint(
    blueprint_dir: Path,
    symbol_index: ApiSymbolIndex,
    *,
    timeout_s: int = 20,
    prefer_bwrap: bool = True,
) -> VerificationReport:
    """Chạy đầy đủ Layer 1 (static AST/API/Standalone/Reconcile) và Layer 2 (sandbox pytest)."""
    bp_dir = Path(blueprint_dir)
    files_checked = (
        sorted(
            p.name
            for p in bp_dir.iterdir()
            if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
        )
        if bp_dir.is_dir()
        else []
    )

    layer1_ok, layer1_issues, reconcile_summary = verify_blueprint_static(
        bp_dir, symbol_index
    )
    if not layer1_ok:
        mode: Literal["bwrap", "local_fallback"] = (
            "bwrap" if (prefer_bwrap and is_bubblewrap_available()) else "local_fallback"
        )
        return VerificationReport(
            ok=False,
            status="UNVERIFIED",
            layer1_ok=False,
            layer2_ok=False,
            sandbox_mode=mode,
            issues=layer1_issues,
            pytest_stdout="Skipped Layer 2 sandbox execution because Layer 1 static checks failed.",
            pytest_returncode=-1,
            files_checked=files_checked,
            reconcile_summary=reconcile_summary,
        )

    layer2_ok, sandbox_mode, pytest_stdout, pytest_rc, layer2_issues = (
        await verify_blueprint_sandbox(
            bp_dir,
            timeout_s=timeout_s,
            prefer_bwrap=prefer_bwrap,
        )
    )
    all_issues = layer1_issues + layer2_issues
    ok = layer1_ok and layer2_ok
    return VerificationReport(
        ok=ok,
        status="VERIFIED" if ok else "UNVERIFIED",
        layer1_ok=layer1_ok,
        layer2_ok=layer2_ok,
        sandbox_mode=sandbox_mode,
        issues=all_issues,
        pytest_stdout=pytest_stdout,
        pytest_returncode=pytest_rc,
        files_checked=files_checked,
        reconcile_summary=reconcile_summary,
    )
