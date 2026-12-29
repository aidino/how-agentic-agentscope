"""Lab 10-1: Hai BubblewrapWorkspace cô lập xử lý hai tệp trùng tên `orders.csv`."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agentscope.workspace import BubblewrapWorkspace

from chapter10.workbench.sandbox import (
    DEFAULT_OUTPUTS_DIR,
    create_safe_workspace,
    sandbox_backend_context,
)

_CALC_SCRIPT = """import csv, json
from decimal import Decimal

total = Decimal("0")
paid_count = 0
with open("/workspace/orders.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["status"] == "paid":
            total += Decimal(row["amount"])
            paid_count += 1

result = {"paid_count": paid_count, "paid_total": str(total)}
with open("/workspace/summary.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result))
"""


async def run_lab() -> dict[str, object]:
    """Chạy kiểm chứng cách ly giữa hai workspace xử lý cùng tên file `orders.csv`."""
    root = DEFAULT_OUTPUTS_DIR / "lab10_1"
    weekday_dir = root / "weekday"
    weekend_dir = root / "weekend"
    host_secret_dir = root / "host_secret"
    for d in (weekday_dir, weekend_dir, host_secret_dir):
        d.mkdir(parents=True, exist_ok=True)

    (weekday_dir / "orders.csv").write_text(
        "id,status,amount\n1,paid,120000.50\n2,unpaid,90000.00\n3,paid,80000.25\n",
        encoding="utf-8",
    )
    (weekend_dir / "orders.csv").write_text(
        "id,status,amount\n1,paid,350000.00\n2,paid,150000.75\n3,refunded,50000.00\n",
        encoding="utf-8",
    )
    (host_secret_dir / "secret.txt").write_text("TOP-SECRET-HOST", encoding="utf-8")

    class _LoopbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"HOST-LOOPBACK-EXPOSED")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    outputs: dict[str, object] = {}
    try:
        for label, work_dir, peer_dir in (
            ("weekday", weekday_dir, weekend_dir),
            ("weekend", weekend_dir, weekday_dir),
        ):
            link_path = work_dir / "secret_symlink.txt"
            if link_path.exists() or link_path.is_symlink():
                link_path.unlink()
            link_path.symlink_to(host_secret_dir / "secret.txt")
            try:
                ws = create_safe_workspace(work_dir, prefer_bubblewrap=True)
                async with sandbox_backend_context(ws, share_net=False) as backend:
                    calc_res = await backend.exec_shell(["python3", "-c", _CALC_SCRIPT])
                    assert calc_res.ok(), calc_res.stderr.decode("utf-8", errors="replace")
                    summary = json.loads(calc_res.stdout.decode("utf-8").strip())

                    # Kiểm tra ngược: đọc chéo workspace, đọc secret host, ghi host, symlink & mạng loopback
                    peer_probe = await backend.exec_shell(["cat", str(peer_dir / "orders.csv")])
                    secret_probe = await backend.exec_shell(["cat", str(host_secret_dir / "secret.txt")])
                    symlink_probe = await backend.exec_shell(["cat", "/workspace/secret_symlink.txt"])
                    net_probe = await backend.exec_shell(
                        [
                            "python3",
                            "-c",
                            (
                                "import socket, sys; "
                                "s = socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=1.5); "
                                "s.close()"
                            ),
                            str(port),
                        ]
                    )
                    escape_path = host_secret_dir / f"escape_from_{label}.txt"
                    write_probe = await backend.exec_shell(
                        ["sh", "-c", f"echo blocked > '{escape_path}'"]
                    )

                    outputs[label] = {
                        "workspace_type": type(ws).__name__,
                        "summary": summary,
                        "peer_read_blocked": not peer_probe.ok(),
                        "host_secret_read_blocked": not secret_probe.ok(),
                        "symlink_escape_blocked": not symlink_probe.ok(),
                        "host_network_blocked": not net_probe.ok(),
                        "host_write_blocked": (not write_probe.ok()) and (not escape_path.exists()),
                    }
                    if isinstance(ws, BubblewrapWorkspace):
                        assert outputs[label]["peer_read_blocked"]
                        assert outputs[label]["host_secret_read_blocked"]
                        assert outputs[label]["symlink_escape_blocked"]
                        assert outputs[label]["host_network_blocked"]
                        assert outputs[label]["host_write_blocked"]
            finally:
                if link_path.is_symlink() or link_path.exists():
                    link_path.unlink()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    assert outputs["weekday"]["summary"]["paid_total"] == "200000.75"
    assert outputs["weekend"]["summary"]["paid_total"] == "500000.75"

    out_path = DEFAULT_OUTPUTS_DIR / "lab10_1_sandbox.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    return outputs


def main() -> None:
    print(json.dumps(asyncio.run(run_lab()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
