"""Tự sửa chương trình kiểm tra (`Program Self-Correction`) + đánh giá ứng viên với `OpenJudge`.

Lưu ý an toàn & tương thích đã xác minh trên `.venv`:
- Kiểm tra AST allowlist + chạy trong tiến trình con (`python -I`) có lọc `env` (không kế
  thừa `DEEPSEEK_API_KEY`/secret), giới hạn `RLIMIT_AS` (512 MiB) & `RLIMIT_CPU` (5s) trên
  Linux/POSIX và timeout chỉ là hàng rào nhẹ cho bài lab trên máy học tập. Lưu ý `python -I`
  một mình KHÔNG loại bỏ `os.environ` và cũng KHÔNG cô lập filesystem; khi triển khai
  production, bắt buộc chạy mã do LLM sinh bên trong sandbox OS/container
  (`BubblewrapWorkspace` ở Chương 10).
- KHÔNG import `openjudge.graders.text.similarity` (kéo `jieba` gây `SyntaxWarning` trên Python 3.12).
- Mọi lỗi `GraderError` / `reason` bắt đầu bằng `"Evaluation error:"` đều được báo tường minh
  (`ok=False`, `error=...`, `combined_score=None`), không âm thầm quy về `0.0`.
- Luôn đóng `judge_model.client` trong khối `finally`.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

_MAX_SUBPROCESS_CPU_SEC = 5
_MAX_SUBPROCESS_MEMORY_BYTES = 512 * 1024 * 1024

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolBase, ToolChunk

from shared.config import DEFAULT_DEEPSEEK_MODEL, load_deepseek_credential, read_env_value

CHAPTER07_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROGRAM_OUTPUT_DIR = CHAPTER07_DIR / "outputs" / "program_evolution"
DEEPSEEK_OPENAI_BASE_URL = "https://api.deepseek.com"

# Phiên bản lỗi cố ý dùng cho Lab 7-2 (Program Self-Correction):
# 1) Bỏ sót công suất đèn lồng và phụ phí biến áp `overhead_w`.
# 2) So sánh `>=` thay vì `>` làm từ chối nhầm đúng biên 40W == 40W.
# 3) Tự mặc định trường thiếu về `0` qua `.get(..., 0)`.
BUGGY_CHECKER_CODE = '''def check_town_plan(plan: dict, venue: dict, inventory: dict) -> dict:
    """Bộ kiểm tra phương án Thị trấn Đèn Lồng (PHIÊN BẢN LỖI)."""
    lanterns = plan.get("lanterns", 0)
    chairs = plan.get("chairs", 0)
    speakers = plan.get("speakers", 0)
    volume = plan.get("volume", 0)

    errors = []
    unit = venue.get("unit_power_w", {"lantern": 2, "chair": 0, "speaker": 30})
    # BUG 1: quên cộng công suất đèn lồng và overhead_w
    total_power_w = speakers * unit["speaker"]

    # BUG 2: dùng >= thay vì > nên từ chối cả trường hợp đúng biên
    if total_power_w >= venue["power_limit_w"]:
        errors.append(f"Power limit exceeded: {total_power_w}W >= {venue['power_limit_w']}W")
    if volume > venue["max_volume"]:
        errors.append(f"Volume too high: {volume}")
    if lanterns > inventory.get("lantern", 0):
        errors.append("Not enough lanterns")
    if chairs > inventory.get("chair", 0):
        errors.append("Not enough chairs")
    if speakers > inventory.get("speaker", 0):
        errors.append("Not enough speakers")
    return {"ok": len(errors) == 0, "errors": errors, "total_power_w": total_power_w}
'''

REFERENCE_FIXED_CHECKER_CODE = '''def check_town_plan(plan: dict, venue: dict, inventory: dict) -> dict:
    """Bộ kiểm tra chuẩn xác cho phương án Thị trấn Đèn Lồng."""
    required = ("lanterns", "chairs", "speakers", "volume")
    errors = []
    for key in required:
        if key not in plan or plan[key] is None:
            errors.append(f"Missing required field: {key}")
        elif isinstance(plan[key], bool) or not isinstance(plan[key], int) or plan[key] < 0:
            errors.append(f"Invalid integer field: {key}")
    if errors:
        return {"ok": False, "errors": errors, "total_power_w": None}

    lanterns = plan["lanterns"]
    chairs = plan["chairs"]
    speakers = plan["speakers"]
    volume = plan["volume"]

    unit = venue.get("unit_power_w", {"lantern": 2, "chair": 0, "speaker": 30})
    overhead = venue.get("overhead_w", 0) if lanterns > 0 else 0
    total_power_w = lanterns * unit["lantern"] + speakers * unit["speaker"] + chairs * unit.get("chair", 0) + overhead

    if lanterns > inventory["lantern"]:
        errors.append(f"Not enough lanterns in inventory: {lanterns} > {inventory['lantern']}")
    if chairs > inventory["chair"]:
        errors.append(f"Not enough chairs in inventory: {chairs} > {inventory['chair']}")
    if speakers > inventory["speaker"]:
        errors.append(f"Not enough speakers in inventory: {speakers} > {inventory['speaker']}")
    if lanterns < venue["min_lanterns"]:
        errors.append(f"Need at least {venue['min_lanterns']} lanterns")
    if chairs < venue["min_chairs"]:
        errors.append(f"Need at least {venue['min_chairs']} chairs")
    if speakers < venue["min_speakers"] or speakers > venue["max_speakers"]:
        errors.append(f"Speakers out of range: {speakers}")
    if volume > venue["max_volume"]:
        errors.append(f"Volume exceeds limit: {volume} > {venue['max_volume']}")
    if total_power_w > venue["power_limit_w"]:
        errors.append(f"Total power exceeds limit: {total_power_w}W > {venue['power_limit_w']}W")

    return {"ok": len(errors) == 0, "errors": errors, "total_power_w": total_power_w}
'''

_BLOCKED_CALL_NAMES = {
    "__import__",
    "breakpoint",
    "compile",
    "delattr",
    "eval",
    "exec",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "type",
    "vars",
}

_CHECKER_TEST_CASES: list[dict[str, Any]] = [
    {
        "name": "valid_plaza",
        "plan": {"lanterns": 3, "chairs": 3, "speakers": 1, "volume": 2},
        "venue": {
            "power_limit_w": 50,
            "overhead_w": 0,
            "max_volume": 3,
            "min_lanterns": 3,
            "min_chairs": 3,
            "min_speakers": 1,
            "max_speakers": 3,
            "unit_power_w": {"lantern": 2, "chair": 0, "speaker": 30},
        },
        "inventory": {"lantern": 6, "chair": 10, "speaker": 3},
        "expected_ok": True,
        "expected_power": 36,
    },
    {
        "name": "exact_boundary_40w",
        "plan": {"lanterns": 5, "chairs": 4, "speakers": 1, "volume": 2},
        "venue": {
            "power_limit_w": 40,
            "overhead_w": 0,
            "max_volume": 2,
            "min_lanterns": 5,
            "min_chairs": 4,
            "min_speakers": 1,
            "max_speakers": 2,
            "unit_power_w": {"lantern": 2, "chair": 0, "speaker": 30},
        },
        "inventory": {"lantern": 6, "chair": 8, "speaker": 2},
        "expected_ok": True,
        "expected_power": 40,
    },
    {
        "name": "over_boundary_39w",
        "plan": {"lanterns": 5, "chairs": 4, "speakers": 1, "volume": 2},
        "venue": {
            "power_limit_w": 39,
            "overhead_w": 0,
            "max_volume": 2,
            "min_lanterns": 5,
            "min_chairs": 4,
            "min_speakers": 1,
            "max_speakers": 2,
            "unit_power_w": {"lantern": 2, "chair": 0, "speaker": 30},
        },
        "inventory": {"lantern": 6, "chair": 8, "speaker": 2},
        "expected_ok": False,
        "expected_power": 40,
    },
    {
        "name": "missing_lanterns_field",
        "plan": {"chairs": 4, "speakers": 1, "volume": 2},
        "venue": {
            "power_limit_w": 50,
            "overhead_w": 0,
            "max_volume": 2,
            "min_lanterns": 0,
            "min_chairs": 4,
            "min_speakers": 1,
            "max_speakers": 2,
            "unit_power_w": {"lantern": 2, "chair": 0, "speaker": 30},
        },
        "inventory": {"lantern": 6, "chair": 8, "speaker": 2},
        "expected_ok": False,
        "expected_power": None,
    },
    {
        "name": "over_inventory",
        "plan": {"lanterns": 7, "chairs": 4, "speakers": 1, "volume": 2},
        "venue": {
            "power_limit_w": 60,
            "overhead_w": 0,
            "max_volume": 2,
            "min_lanterns": 3,
            "min_chairs": 4,
            "min_speakers": 1,
            "max_speakers": 2,
            "unit_power_w": {"lantern": 2, "chair": 0, "speaker": 30},
        },
        "inventory": {"lantern": 6, "chair": 8, "speaker": 2},
        "expected_ok": False,
        "expected_power": 44,
    },
    {
        "name": "library_silent_mode",
        "plan": {"lanterns": 4, "chairs": 6, "speakers": 1, "volume": 0},
        "venue": {
            "power_limit_w": 50,
            "overhead_w": 0,
            "max_volume": 0,
            "min_lanterns": 4,
            "min_chairs": 6,
            "min_speakers": 0,
            "max_speakers": 0,
            "unit_power_w": {"lantern": 2, "chair": 0, "speaker": 30},
        },
        "inventory": {"lantern": 6, "chair": 10, "speaker": 1},
        "expected_ok": False,
        "expected_power": 38,
    },
    {
        "name": "overhead_power_trap",
        "plan": {"lanterns": 5, "chairs": 4, "speakers": 1, "volume": 2},
        "venue": {
            "power_limit_w": 40,
            "overhead_w": 4,
            "max_volume": 2,
            "min_lanterns": 5,
            "min_chairs": 4,
            "min_speakers": 1,
            "max_speakers": 2,
            "unit_power_w": {"lantern": 2, "chair": 0, "speaker": 30},
        },
        "inventory": {"lantern": 6, "chair": 8, "speaker": 2},
        "expected_ok": False,
        "expected_power": 44,
    },
]

_SUBPROCESS_RUNNER = r"""
import json, sys

payload = json.loads(sys.stdin.read())
source = payload["source"]
cases = payload["cases"]

safe_builtins = {
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "TypeError": TypeError,
}
ns = {"__builtins__": safe_builtins}
exec(compile(source, "<candidate_checker>", "exec"), ns, ns)
fn = ns.get("check_town_plan")
if not callable(fn):
    print(json.dumps({"fatal": "Thiếu hàm check_town_plan(plan, venue, inventory)."}))
    sys.exit(0)

failed_tests = []
failures = []
passed_count = 0
for tc in cases:
    try:
        res = fn(dict(tc["plan"]), dict(tc["venue"]), dict(tc["inventory"]))
        if not isinstance(res, dict):
            raise TypeError(f"Expected dict result, got {type(res).__name__}")
        actual_ok = bool(res.get("ok"))
        actual_power = res.get("total_power_w")
        errors = res.get("errors", [])
        ok_match = actual_ok == tc["expected_ok"]
        power_match = actual_power == tc["expected_power"]
        errs_match = (isinstance(errors, list) and (len(errors) > 0 if not tc["expected_ok"] else len(errors) == 0))
        if ok_match and power_match and errs_match:
            passed_count += 1
        else:
            failed_tests.append(tc["name"])
            failures.append(
                f"{tc['name']}: expected(ok={tc['expected_ok']}, power={tc['expected_power']}), "
                f"got(ok={actual_ok}, power={actual_power}, errors={errors})"
            )
    except Exception as exc:
        failed_tests.append(tc["name"])
        failures.append(f"{tc['name']}: exception {type(exc).__name__}: {exc}")

print(json.dumps({
    "passed_count": passed_count,
    "total_count": len(cases),
    "failed_tests": failed_tests,
    "failures": failures,
}))
"""


def _build_sanitized_env() -> dict[str, str]:
    """Tạo env tối thiểu cho subprocess checker, tuyệt đối không rò rỉ secret/API key."""
    return {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }


def _limit_subprocess_resources() -> None:
    """Giới hạn CPU (5s) và bộ nhớ ảo (512 MiB) trên Linux/POSIX trước khi chạy mã ứng viên."""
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


def validate_candidate_ast(source: str) -> tuple[bool, list[str]]:
    """Kiểm tra tĩnh AST để chặn import/I/O/dunder và bắt buộc `check_town_plan` ở top-level."""
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename="<candidate_checker>")
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    has_checker_fn = any(
        isinstance(node, ast.FunctionDef) and node.name == "check_town_plan"
        for node in tree.body
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            errors.append("Không cho phép import module trong checker thuần.")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef)):
            errors.append(f"Cấu trúc không được phép: {type(node).__name__}.")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _BLOCKED_CALL_NAMES:
                errors.append(f"Lời gọi bị chặn: {node.func.id}()")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            errors.append(f"Không cho phép truy cập thuộc tính nội bộ/dunder: .{node.attr}")
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            errors.append(f"Không cho phép truy cập định danh dunder: {node.id}")

    if not has_checker_fn:
        errors.append("Thiếu định nghĩa hàm top-level `check_town_plan(plan, venue, inventory)`.")

    return len(errors) == 0, errors


def run_checker_verification(
    source: str,
    *,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Chạy kiểm chứng độc lập mã checker qua AST allowlist + subprocess `-I` có timeout."""
    ast_ok, ast_errors = validate_candidate_ast(source)
    if not ast_ok:
        return {
            "passed": False,
            "passed_count": 0,
            "total_count": len(_CHECKER_TEST_CASES),
            "score": 0.0,
            "failed_tests": [tc["name"] for tc in _CHECKER_TEST_CASES],
            "failures": ast_errors,
            "ast_errors": ast_errors,
            "timed_out": False,
        }

    stdin_payload = json.dumps({"source": source, "cases": _CHECKER_TEST_CASES})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SUBPROCESS_RUNNER],
            input=stdin_payload,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=tempfile.gettempdir(),
            env=_build_sanitized_env(),
            preexec_fn=_limit_subprocess_resources if resource is not None else None,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "passed_count": 0,
            "total_count": len(_CHECKER_TEST_CASES),
            "score": 0.0,
            "failed_tests": [tc["name"] for tc in _CHECKER_TEST_CASES],
            "failures": [f"Quá thời gian thực thi ({timeout_sec}s)."],
            "ast_errors": [],
            "timed_out": True,
        }

    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or f"returncode={proc.returncode}").strip()
        return {
            "passed": False,
            "passed_count": 0,
            "total_count": len(_CHECKER_TEST_CASES),
            "score": 0.0,
            "failed_tests": [tc["name"] for tc in _CHECKER_TEST_CASES],
            "failures": [f"Subprocess lỗi: {err_msg}"],
            "ast_errors": [],
            "timed_out": False,
        }

    raw_stdout = proc.stdout.strip()
    try:
        result = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        return {
            "passed": False,
            "passed_count": 0,
            "total_count": len(_CHECKER_TEST_CASES),
            "score": 0.0,
            "failed_tests": [tc["name"] for tc in _CHECKER_TEST_CASES],
            "failures": [
                f"Subprocess trả về JSON không hợp lệ: {exc.msg} (stdout={raw_stdout[:200]!r})"
            ],
            "ast_errors": [],
            "timed_out": False,
        }
    if "fatal" in result:
        return {
            "passed": False,
            "passed_count": 0,
            "total_count": len(_CHECKER_TEST_CASES),
            "score": 0.0,
            "failed_tests": [tc["name"] for tc in _CHECKER_TEST_CASES],
            "failures": [result["fatal"]],
            "ast_errors": [],
            "timed_out": False,
        }

    passed_count = int(result["passed_count"])
    total_count = int(result["total_count"])
    return {
        "passed": passed_count == total_count,
        "passed_count": passed_count,
        "total_count": total_count,
        "score": round(passed_count / max(1, total_count), 4),
        "failed_tests": list(result["failed_tests"]),
        "failures": list(result["failures"]),
        "ast_errors": [],
        "timed_out": False,
    }


def build_program_repair_tools(target_file: Path) -> list[ToolBase]:
    """Tạo bộ tool tự sửa mã checker bị bó hẹp duy nhất vào `target_file`."""
    resolved = Path(target_file).resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)

    async def read_checker_code() -> ToolChunk:
        """Đọc mã nguồn `check_town_plan` hiện tại."""
        if not resolved.is_file():
            return ToolChunk(
                content=[TextBlock(text=f"Không tìm thấy tệp: {resolved.name}")],
                state=ToolResultState.ERROR,
                is_last=True,
            )
        return ToolChunk(
            content=[TextBlock(text=resolved.read_text(encoding="utf-8"))],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    async def write_checker_code(code: str) -> ToolChunk:
        """Ghi đè bản vá Python mới vào tệp checker duy nhất được phép."""
        resolved.write_text(code, encoding="utf-8")
        return ToolChunk(
            content=[TextBlock(text=f"Đã ghi bản vá vào {resolved.name} ({len(code)} ký tự).")],
            state=ToolResultState.SUCCESS,
            is_last=True,
        )

    async def run_checker_tests() -> ToolChunk:
        """Chạy 7 test case xác định trên tệp checker hiện tại (AST check + subprocess cách ly)."""
        if not resolved.is_file():
            return ToolChunk(
                content=[TextBlock(text=f"Chưa có tệp {resolved.name} để kiểm thử.")],
                state=ToolResultState.ERROR,
                is_last=True,
            )
        report = run_checker_verification(resolved.read_text(encoding="utf-8"))
        return ToolChunk(
            content=[TextBlock(text=json.dumps(report, ensure_ascii=False, indent=2))],
            state=ToolResultState.SUCCESS if report["passed"] else ToolResultState.ERROR,
            is_last=True,
        )

    return [
        FunctionTool(read_checker_code, is_read_only=True),
        # Cả ghi file và chạy subprocess đều bắt buộc is_read_only=False!
        FunctionTool(write_checker_code, is_read_only=False),
        FunctionTool(run_checker_tests, is_read_only=False),
    ]


def create_openjudge_deepseek_model(
    model_name: str | None = None,
    *,
    temperature: float = 0.0,
    env_path: Path | None = None,
) -> Any:
    """Khởi tạo `openjudge.models.openai_chat_model.OpenAIChatModel` trỏ tới DeepSeek API."""
    from openjudge.models.openai_chat_model import OpenAIChatModel

    credential = load_deepseek_credential(env_path=env_path)
    resolved_model = (
        model_name
        or read_env_value("DEEPSEEK_MODEL", env_path=env_path)
        or DEFAULT_DEEPSEEK_MODEL
    )
    return OpenAIChatModel(
        model=resolved_model,
        api_key=credential.api_key.get_secret_value(),
        base_url=DEEPSEEK_OPENAI_BASE_URL,
        stream=False,
        temperature=temperature,
    )


def parse_openjudge_score(result: Any) -> tuple[float | None, str, str | None]:
    """Tách `(score, reason, error)` và phát hiện lỗi kể cả khi grader trả `score=0.0`."""
    reason = str(getattr(result, "reason", "") or "")
    raw_error = getattr(result, "error", None)
    if raw_error:
        err_text = str(raw_error)
        return None, reason or f"Evaluation error: {err_text}", err_text
    if type(result).__name__ == "GraderError":
        err_text = reason or "OpenJudge returned GraderError"
        return None, err_text, err_text
    if reason.startswith("Evaluation error:"):
        return None, reason, reason
    raw_score = getattr(result, "score", None)
    if raw_score is None:
        return None, reason or "Missing score", "OpenJudge returned score=None"
    return float(raw_score), reason, None


async def evaluate_candidate_with_openjudge(
    task_prompt: str,
    candidate_text: str,
    *,
    reference_response: str = "",
    env_score: float | None = None,
    is_python_code: bool = False,
    trajectory_messages: list[dict[str, Any]] | None = None,
    reference_step_count: int | None = None,
    use_llm_judge: bool = True,
    language: Literal["en", "zh"] = "en",
    env_path: Path | None = None,
) -> dict[str, Any]:
    """Đánh giá ứng viên (`SKILL.md` hoặc mã checker) bằng verifier + `py-openjudge==0.2.5`.

    Không bao giờ import `openjudge.graders.text.similarity`.
    Khi gặp lỗi OpenJudge, trả `ok=False`, `error=...` và `combined_score=None`.
    """
    from openjudge.graders.code.code_style import CodeStyleGrader
    from openjudge.graders.code.syntax_checker import SyntaxCheckGrader

    scores: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    if is_python_code:
        wrapped = candidate_text if "```python" in candidate_text else f"```python\n{candidate_text}\n```"
        syn_s, syn_r, syn_e = parse_openjudge_score(await SyntaxCheckGrader().aevaluate(response=wrapped))
        sty_s, sty_r, sty_e = parse_openjudge_score(await CodeStyleGrader().aevaluate(response=wrapped))
        scores["syntax_check"] = {"score": syn_s, "scale": "0..1", "reason": syn_r, "error": syn_e}
        scores["code_style"] = {"score": sty_s, "scale": "0..1", "reason": sty_r, "error": sty_e}
        errors.extend(e for e in (syn_e, sty_e) if e)

    if trajectory_messages:
        from openjudge.graders.agent.trajectory.trajectory_step_efficiency import (
            TrajectoryStepEfficiencyGrader,
        )

        eff_grader = TrajectoryStepEfficiencyGrader(reference_step_count=reference_step_count)
        eff_s, eff_r, eff_e = parse_openjudge_score(
            await eff_grader.aevaluate(messages=trajectory_messages)
        )
        scores["trajectory_step_efficiency"] = {
            "score": eff_s,
            "scale": "0..1",
            "reason": eff_r,
            "error": eff_e,
        }
        if eff_e:
            errors.append(eff_e)

    if not use_llm_judge:
        combined: float | None = None
        if not errors:
            if env_score is not None:
                combined = round(float(env_score), 4)
            elif "syntax_check" in scores and scores["syntax_check"]["score"] is not None:
                combined = round(float(scores["syntax_check"]["score"]), 4)
        return {
            "backend": "openjudge:offline",
            "ok": not errors,
            "error": "; ".join(errors) if errors else None,
            "env_score": env_score,
            "openjudge_norm_score": None,
            "combined_score": combined,
            "scores": scores,
        }

    from openjudge.graders.common.correctness import CorrectnessGrader
    from openjudge.graders.common.instruction_following import InstructionFollowingGrader
    from openjudge.models.schema.prompt_template import LanguageEnum

    lang_enum = LanguageEnum.ZH if language == "zh" else LanguageEnum.EN
    judge_model = create_openjudge_deepseek_model(env_path=env_path)
    llm_norm_values: list[float] = []
    try:
        inst_grader = InstructionFollowingGrader(model=judge_model, language=lang_enum)
        inst_res = await inst_grader.aevaluate(
            instruction=(
                "The candidate must enforce inspecting venue rules and inventory first, "
                "summing all powered devices (lanterns, speakers, and optional overhead_w), "
                "respecting exact boundary equality (`== power_limit_w`), validating required fields "
                "without defaulting missing values to 0, and keeping venue-specific scopes isolated."
            ),
            query=task_prompt,
            response=candidate_text,
        )
        inst_s, inst_r, inst_e = parse_openjudge_score(inst_res)
        scores["instruction_following"] = {
            "score": inst_s,
            "scale": "1..5",
            "reason": inst_r,
            "error": inst_e,
        }
        if inst_e:
            errors.append(inst_e)
        elif inst_s is not None:
            llm_norm_values.append(max(0.0, min(1.0, (inst_s - 1.0) / 4.0)))

        corr_grader = CorrectnessGrader(model=judge_model, language=lang_enum)
        corr_res = await corr_grader.aevaluate(
            query=task_prompt,
            response=candidate_text,
            reference_response=reference_response,
        )
        corr_s, corr_r, corr_e = parse_openjudge_score(corr_res)
        scores["correctness"] = {
            "score": corr_s,
            "scale": "1..5",
            "reason": corr_r,
            "error": corr_e,
        }
        if corr_e:
            errors.append(corr_e)
        elif corr_s is not None:
            llm_norm_values.append(max(0.0, min(1.0, (corr_s - 1.0) / 4.0)))

        if is_python_code:
            from openjudge.graders.code.code_bug_detection import CodeBugDetectionGrader

            bug_grader = CodeBugDetectionGrader(model=judge_model, language=lang_enum)
            bug_res = await bug_grader.aevaluate(query=task_prompt, response=candidate_text)
            bug_s, bug_r, bug_e = parse_openjudge_score(bug_res)
            scores["code_bug_detection"] = {
                "score": bug_s,
                "scale": "1..5",
                "reason": bug_r,
                "error": bug_e,
            }
            if bug_e:
                errors.append(bug_e)
            elif bug_s is not None:
                llm_norm_values.append(max(0.0, min(1.0, (bug_s - 1.0) / 4.0)))
    finally:
        client = getattr(judge_model, "client", None)
        if client is not None and hasattr(client, "close"):
            await client.close()

    if errors:
        return {
            "backend": "openjudge:hybrid_llm",
            "ok": False,
            "error": "; ".join(errors),
            "env_score": env_score,
            "openjudge_norm_score": None,
            "combined_score": None,
            "scores": scores,
        }

    openjudge_norm = round(sum(llm_norm_values) / len(llm_norm_values), 4) if llm_norm_values else None
    if env_score is not None and openjudge_norm is not None:
        combined_score: float | None = round(0.6 * float(env_score) + 0.4 * openjudge_norm, 4)
    elif env_score is not None:
        combined_score = round(float(env_score), 4)
    else:
        combined_score = openjudge_norm

    return {
        "backend": "openjudge:hybrid_llm",
        "ok": True,
        "error": None,
        "env_score": env_score,
        "openjudge_norm_score": openjudge_norm,
        "combined_score": combined_score,
        "scores": scores,
    }
