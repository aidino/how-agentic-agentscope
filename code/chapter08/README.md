# Chương 8 — Agentic RL (*Calculator* & *Returns* CPU Envs, GRPO/GiGPO, `OpenJudge`, `Trinity-RFT` / `TuFT`)

Mã nguồn thực hành cho [Chương 8: Agentic RL](../../docs/part02/chapter08.md), chạy trực tiếp trên CPU với `agentscope==2.0.13`, `py-openjudge==0.2.5`, `pyyaml`, và `DeepSeekChatModel` (**không cài PyTorch/vLLM/Ray** trên máy 8 GB VRAM; kèm cấu hình YAML & workflow mẫu đã kiểm chứng schema chuẩn `Trinity-RFT==0.6.0` và `TuFT==0.2.2`).

## Cấu trúc thư mục

```text
code/chapter08/
├── envs/
│   ├── __init__.py
│   ├── calculator_env.py          # CalculatorEnv (AST an toàn, rel_tol=1e-4, abs_tol=1.0, require_format=True, tool permissions)
│   └── returns_env.py             # ReturnsEnv (R104, draft versioning, customer_revision, anchor state key)
├── rl/
│   ├── __init__.py
│   ├── advantages.py              # GRPO (episode-level) & GiGPO (episode + anchor step-level) + bảng Markdown
│   ├── rewards.py                 # Verifiable DB reward + OpenJudge rubric (InstructionFollowing, ResponseHelpfulness)
│   └── rollout_collector.py       # Thu thập nhóm rollout cô lập bằng AgentScope Agent + DeepSeekChatModel
├── trinity_rft/
│   ├── __init__.py
│   ├── config_returns_gigpo.yaml  # Cấu hình YAML chuẩn schema Trinity-RFT v0.6.0 cho GPU cluster
│   ├── returns_workflow.py        # Mẫu ReturnsGiGPOWorkflow bám hợp đồng MultiTurnWorkflow v0.6.0
│   └── validate_config.py         # Validator offline cho Trinity-RFT v0.6.0 & TuFT v0.2.2
├── configs/
│   └── tuft_rl_job.yaml           # Cấu hình máy chủ TuFT v0.2.2 (capabilities: [training, sampling])
└── tests/
    ├── test_ch08_offline.py       # 10 test xác định offline (0 LLM token)
    └── test_ch08_live.py          # 2 kịch bản live DeepSeek (G=4 Calculator + G=3 Returns customer revision)
```

> **Thư mục dữ liệu tạm:** Mọi file JSONL rollout (`live_calculator_g4.jsonl`, `live_returns_g3.jsonl`) mặc định ghi vào `code/chapter08/outputs/` (đã nằm trong `.gitignore`).

## Chạy nhanh

### 1. Cài đặt phụ thuộc nhẹ (`--extra rl`)

```bash
uv sync --python 3.12 --extra dev --extra rag --extra memory --extra rl
```

### 2. Chạy kiểm thử

```bash
# Chỉ chạy unit test offline (0 token, nhanh)
uv run pytest code/chapter08/tests/test_ch08_offline.py -v

# Chạy toàn bộ offline + 2 kịch bản live DeepSeek & OpenJudge
uv run pytest code/chapter08/tests/ -v -s
```

### 3. Kiểm tra schema cấu hình GPU cluster offline

```bash
uv run python -c "from pathlib import Path; from chapter08.trinity_rft.validate_config import validate_trinity_config, validate_tuft_config; print('trinity:', validate_trinity_config(Path('code/chapter08/trinity_rft/config_returns_gigpo.yaml'))); print('tuft:', validate_tuft_config(Path('code/chapter08/configs/tuft_rl_job.yaml'), require_rl_capabilities=True))"
```

## Ghi chú tương thích & an toàn

- **Quyền công cụ trung thực:** `submit_answer`, `ask_customer`, `prepare_return`, `confirm_return`, `issue_refund`, `exchange_item`, và `finish` đều đặt `is_read_only=False` và chạy dưới `PermissionContext(mode=PermissionMode.DEFAULT, allow_rules={...})` (qua `build_returns_permission_context()` cho `ReturnsEnv`).
- **AST calculator an toàn:** `CalculatorEnv.calculate()` chỉ phân tích cú pháp số học qua `ast.parse(..., mode="eval")`, chặn tuyệt đối `import`, truy cập thuộc tính hay `eval()` trần.
- **OpenJudge an toàn trên Python 3.12:** Không import `openjudge.graders.text.similarity` (tránh `jieba` `SyntaxWarning`); luôn đóng `judge_model.client` trong `finally`; mọi lỗi `GraderError` / `"Evaluation error:"` báo tường minh `ok=False, judge_score=None, error=...`.
- **Triển khai GPU cluster:** Xem hướng dẫn đầy đủ chạy `trinity run --config code/chapter08/trinity_rft/config_returns_gigpo.yaml` và `tuft launch --config code/chapter08/configs/tuft_rl_job.yaml` trong [Chương 8](../../docs/part02/chapter08.md).
