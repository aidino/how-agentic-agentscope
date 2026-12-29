# Chương 6 — Cộng tác Đa Agent (*Tech Editorial & Code Studio*)

Mã nguồn thực hành cho [Chương 6: Cộng tác Đa Agent](../../docs/part02/chapter06.md), chạy 100% bằng `DeepSeekChatModel`, `agentscope==2.0.13` (`TeamPipeline`, `TeamMember`, `SOPEngine`, `SOPStepBase`) và `py-openjudge==0.2.5` (không cần Docker hay mô hình VLM ngoài).

## Cấu trúc thư mục

```text
code/chapter06/
├── data/
│   └── briefs/async_rate_limiter.md     # Brief đầu vào cho Tech Editorial & Code Studio
├── studio/
│   ├── agents.py                        # 4 vai trò agent + workspace-jailed tools + PermissionContext
│   ├── team_workflow.py                 # build_editorial_team() trên TeamPipeline (reset_members=True)
│   ├── sop_workflow.py                  # build_editorial_sop() trên SOPEngine + MilestoneGateStep
│   ├── critic.py                        # OpenJudge Critic (SyntaxCheck, CodeStyle, Completeness, IF, BugDetection)
│   ├── reconciler.py                    # Đối chiếu chéo AST/tên API/syntax/runtime + SHA-256 hash
│   └── main.py                          # CLI entry point (--mode team|sop|critic)
├── labs/
│   ├── lab6_1_team_delegation.py        # Delegation (TeamAssign) vs Hand-off (HandoffSession)
│   ├── lab6_2_subagent_isolation.py     # Cô lập ngữ cảnh vs nhồi log nháp + Collaboration Tax
│   ├── lab6_3_sop_milestones.py         # Milestone gate chặn/thử lại trong SOPEngine
│   └── lab6_4_reconciliation.py         # Phát hiện doc ↔ code lệch & đổi SHA-256 sau sửa
└── tests/
    ├── test_ch06_offline.py             # 14 bài kiểm thử offline (0 LLM token)
    └── test_ch06_live.py                # 3 kịch bản live DeepSeek + OpenJudge
```

> **Lưu ý thư mục runtime:** Mọi tệp sản phẩm sinh ra khi chạy CLI hoặc lab đều mặc định nằm dưới `code/chapter06/outputs/` (đã nằm trong `.gitignore`), không bao giờ ghi đè vào `code/chapter06/data/`.

## Chạy nhanh

### 1. Chạy kiểm thử

```bash
# Chỉ chạy 14 unit test offline (0 token, nhanh)
uv run pytest code/chapter06/tests/test_ch06_offline.py -v

# Chạy toàn bộ 17 test (14 offline + 3 kịch bản live DeepSeek & OpenJudge)
uv run pytest code/chapter06/tests/ -v -s
```

### 2. Chạy *Tech Editorial & Code Studio*

```bash
# Điều phối đội Leader-Workers qua TeamPipeline (sinh outputs/studio_run/{article.md,rate_limiter.py})
uv run python -m chapter06.studio.main --mode team --verbose

# Chạy theo chuỗi mốc kiểm chứng SOPEngine
uv run python -m chapter06.studio.main --mode sop --workspace code/chapter06/outputs/sop_run

# Chấm điểm bản nháp đã sinh bằng OpenJudge Critic
uv run python -m chapter06.studio.main --mode critic
uv run python -m chapter06.studio.main --mode critic --offline
```

### 3. Chạy 4 bài lab độc lập

```bash
uv run python -m chapter06.labs.lab6_1_team_delegation
uv run python -m chapter06.labs.lab6_2_subagent_isolation
uv run python -m chapter06.labs.lab6_3_sop_milestones
uv run python -m chapter06.labs.lab6_4_reconciliation
```

## Ghi chú tương thích

- `studio/critic.py` cố ý **không** import `openjudge.graders.text.similarity` để tránh cảnh báo `SyntaxWarning` từ `jieba` trên Python 3.12.
- Mọi lỗi API / parse JSON từ OpenJudge (`GraderError` hoặc `reason` bắt đầu bằng `"Evaluation error:"`) đều được trả về `ok=False`, `score=None`, `error=...` thay vì âm thầm coi là `0.0`.
- `A2AAgent` có sẵn trong `agentscope.agent`, nhưng cần cài thêm extra `agentscope[a2a]` (`a2a-sdk>=1.1.1`) khi kết nối tới server A2A 1.0 từ xa.
