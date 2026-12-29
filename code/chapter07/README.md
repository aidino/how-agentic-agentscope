# Chương 7 — Agent Tự tiến hóa (*Thị trấn Đèn Lồng — Mini Town*)

Mã nguồn thực hành cho [Chương 7: Agent Tự tiến hóa](../../docs/part02/chapter07.md), chạy trên `agentscope==2.0.13` (`LocalSkillLoader`, `Toolkit`, `TracingMiddleware`, `PermissionEngine`), `reme-ai==0.4.2.3` (`ReMeMiddleware`), `py-openjudge==0.2.5` và `DeepSeekChatModel` (không cần Docker hay GPU).

## Cấu trúc thư mục

```text
code/chapter07/
├── town/
│   ├── __init__.py
│   ├── scenarios.py             # 4 kịch bản: plaza_trial, riverbank_relay, library_quiet, workshop_boundary
│   └── env.py                   # MiniTownEnv + build_town_tools() + build_scoped_permission_context()
├── evolution/
│   ├── __init__.py
│   ├── candidate_archive.py     # CandidateArchive (append-only, anti-regression gate, rollback)
│   ├── skill_evolver.py         # evolve_skill_from_failure(), hot-reload LocalSkillLoader & ReMe bridge
│   ├── program_evolver.py       # BUGGY_CHECKER_CODE, AST top-level guard, sanitized subprocess verifier & OpenJudge scorer
│   └── main.py                  # CLI entry point (--mode skill|program|archive|all [--live])
└── tests/
    ├── test_ch07_offline.py     # 13 unit test xác định (0 LLM token)
    └── test_ch07_live.py        # 3 kịch bản live DeepSeek cô lập hoàn toàn
```

> **Lưu ý thư mục runtime:** Mọi dữ liệu tạm, `SKILL.md`, workspace `ReMe`, kho `CandidateArchive` và script sửa lỗi sinh ra khi chạy CLI đều mặc định nằm dưới `code/chapter07/outputs/` (đã nằm trong `.gitignore`), tuyệt đối không ghi vào `code/chapter07/data/`.

## Chạy nhanh

### 1. Chạy kiểm thử

```bash
# Chỉ chạy unit test offline (13 test, 0 token, nhanh)
uv run pytest code/chapter07/tests/test_ch07_offline.py -v

# Chạy toàn bộ offline + 3 kịch bản live DeepSeek & OpenJudge (16 test)
uv run pytest code/chapter07/tests/ -v -s
```

### 2. Chạy CLI minh họa

```bash
# Demo offline (0 token): verifier lỗi vs chuẩn + CandidateArchive chống thoái hóa
uv run python -m chapter07.evolution.main --mode all

# Demo live với DeepSeek API & OpenJudge
uv run python -m chapter07.evolution.main --mode skill --live
uv run python -m chapter07.evolution.main --mode program --live
uv run python -m chapter07.evolution.main --mode archive --live
```

## Ghi chú tương thích & an toàn

- **`LocalSkillLoader` cache `mtime`:** `evolve_skill_from_failure()` ghi nguyên tử (`tmp` + `os.replace`) và đảm bảo nâng `st_mtime` nếu trùng tick filesystem để `LocalSkillLoader` luôn nạp nóng bản mới mà không cần khởi tạo lại Agent.
- **Quyền công cụ trung thực:** `preview_plan`, `submit_plan`, `write_checker_code`, `run_checker_tests` đều đặt `is_read_only=False` và chạy dưới `PermissionContext(mode=PermissionMode.DEFAULT, allow_rules={...})`.
- **OpenJudge an toàn trên Python 3.12:** Không import `openjudge.graders.text.similarity` (tránh `jieba` `SyntaxWarning`); mọi lỗi `GraderError` / `"Evaluation error:"` được báo tường minh `ok=False, combined_score=None, error=...`; luôn đóng `judge_model.client` trong `finally`.
- **Giới hạn sandbox:** `python -I` một mình **không** xóa `os.environ` và **không** cô lập filesystem. `program_evolver.py` kiểm tra `check_town_plan` ở AST top-level, truyền `env` tối thiểu đã lọc bỏ secret (`DEEPSEEK_API_KEY`), giới hạn `RLIMIT_AS` (512 MiB) & `RLIMIT_CPU` (5s) trên Linux/POSIX và bắt `json.JSONDecodeError`. Khi triển khai production, cần cô lập bằng `BubblewrapWorkspace`, container hoặc microVM (xem Chương 10).
- **Đăng ký công cụ `ReMe` & `CandidateArchive`:** `create_town_agent()` đăng ký `await reme_middleware.list_tools()` vào `Toolkit` để `memory_search` hoạt động ở mode `agent_control`/`both`. `CandidateArchive` ghi artifact trước khi đột biến bộ nhớ, ghim `pinned_by_rollback=True` sau `rollback()`, và hiện chỉ dùng cho đơn tiến trình (production nên bổ sung file lock / DB và vector hồi quy đa tác vụ).
