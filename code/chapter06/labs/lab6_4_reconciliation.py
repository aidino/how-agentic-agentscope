"""Lab 6-4: Kiểm tra đồng bộ tài liệu ↔ mã nguồn (`reconcile_artifacts`) và vô hiệu hóa báo cáo theo SHA-256.

Chạy trực tiếp:
  uv run python -m chapter06.labs.lab6_4_reconciliation
"""

from __future__ import annotations

from pathlib import Path

from chapter06.studio.agents import DEFAULT_STUDIO_OUTPUT_DIR
from chapter06.studio.reconciler import format_reconciliation_report, reconcile_artifacts


def run_reconciliation_demo(output_dir: Path | None = None) -> None:
    ws = (output_dir or (DEFAULT_STUDIO_OUTPUT_DIR / "lab6_4")).resolve()
    ws.mkdir(parents=True, exist_ok=True)

    code_path = ws / "rate_limiter.py"
    doc_path = ws / "article.md"

    code_path.write_text(
        '''def rate_limit(tokens: int) -> bool:
    """Trả True nếu số token hợp lệ."""
    return tokens > 0


if __name__ == "__main__":
    assert rate_limit(1)
    print("OK: rate_limit verified")
''',
        encoding="utf-8",
    )
    doc_path.write_text(
        """# Demo Reconciliation

Gọi hàm `limit_calls(1)` để kiểm tra giới hạn tốc độ.

```python
from rate_limiter import limit_calls
print(limit_calls(1))
```
""",
        encoding="utf-8",
    )

    print("=== Lần 1 (tài liệu lệch tên hàm với mã nguồn) ===")
    r1 = reconcile_artifacts(doc_path, code_path)
    print(format_reconciliation_report(r1))

    doc_path.write_text(
        """# Demo Reconciliation

Gọi hàm `rate_limit(1)` để kiểm tra giới hạn tốc độ.

```python
from rate_limiter import rate_limit
print(rate_limit(1))
```
""",
        encoding="utf-8",
    )

    print("\n=== Lần 2 (sau khi đồng bộ tên hàm — hash doc đổi, báo cáo cũ hết hiệu lực) ===")
    r2 = reconcile_artifacts(doc_path, code_path)
    print(format_reconciliation_report(r2))
    print(f"\nHash doc thay đổi: {r1['doc_sha256'][:12]} -> {r2['doc_sha256'][:12]}")


def main() -> None:
    run_reconciliation_demo()


if __name__ == "__main__":
    main()
