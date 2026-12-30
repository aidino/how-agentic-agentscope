---
name: architecture_advisor
description: Hướng dẫn ánh xạ bài toán thực tế sang đúng tổ hợp kiến trúc 10 chương của how-agentic-agentscope trên AgentScope 2.0.13.
---

# Tư vấn Kiến trúc AI Agent (`architecture_advisor`)

Dùng playbook này khi người dùng mô tả một AI Agent mới (ví dụ *Server Monitoring*, *Support Bot*, *Code Reviewer*, *Data Ops*) và cần bản thiết kế `BLUEPRINT.md` bám sát giáo trình Chương 1–10.

## 1. Bảng ánh xạ nhanh theo bài toán thực tế

| Nhu cầu trong bài toán | Chương | Thành phần chuẩn `agentscope==2.0.13` |
| --- | --- | --- |
| Vòng lặp ReAct, streaming event, trạng thái phiên | Ch 1 | `Agent`, `ReActConfig`, `EventBase`, `AgentState` |
| Gọi lệnh/API ngoài, MCP, quyền thực thi, HITL | Ch 2 | `ToolBase`, `Toolkit`, `ToolGroup`, `MCPClient`, `LocalSkillLoader`, `PermissionEngine` |
| Log/dữ liệu dài, cửa sổ ngữ cảnh hẹp, chi phí token | Ch 3 | `ContextConfig`, `Offloader`, `TracingMiddleware`, prefix caching |
| Tra cứu tài liệu/runbook nội bộ có trích dẫn | Ch 4 | `KnowledgeBase`, `ZvecStore`, BM25 union + RRF, `LocalEmbeddingModel` |
| Ghi nhớ lịch sử sự cố, cấu hình quen thuộc qua phiên | Ch 5 | `ReMe` (`memory_search` chỉ đọc 0-LLM, thẻ daily card xác định) |
| Quy trình nhiều pha có cách ly ngữ cảnh | Ch 6 | `SOPEngine`, `SOPStepBase`, `TeamPipeline`, AST reconciler |
| Tự sửa code/cấu hình hoặc đúc kết `SKILL.md` từ lỗi | Ch 7 | Vòng sửa có giới hạn kèm traceback thật, hot-reload `LocalSkillLoader` |
| Đánh giá chất lượng, reward/trajectory JSONL | Ch 8 | Trajectory logging JSONL, `py-openjudge` (tùy chọn `--judge`) |
| Rủi ro thao tác vật lý/production (SSH, restart, xóa) | Ch 9 | Tách `is_read_only=True` vs mutating, `PermissionEngine` ask/deny, dry-run |
| Cô lập thực thi, bền vững phiên, HTTP API, budget | Ch 10 | `BubblewrapBackend`, SQLite WAL, `ReplyBudgetControlMiddleware`, `agentscope.app.create_app` |

## 2. Cấu trúc bắt buộc cho `BLUEPRINT.md`

1. **Bài toán & Ràng buộc an toàn:** Mục tiêu, đầu vào/đầu ra, hành động chỉ đọc vs hành động cần phê duyệt con người (HITL).
2. **Sơ đồ kiến trúc (Mermaid `flowchart`):** Thể hiện rõ luồng dữ liệu, tầng tool/permission, RAG/memory, sandbox và model backend.
3. **Bảng ánh xạ Chương 1–10 có trích dẫn thật:** Chỉ trích dẫn đường dẫn `docs/` và `code/` lấy từ kết quả tra cứu (`CourseIndexer`), không tự bịa số dòng hay tên file.
4. **Danh sách công cụ & Chính sách quyền:** Liệt kê tên tool, `is_read_only`, tham số xác thực, timeout và cách xử lý lỗi.
5. **Checklist Production & Tối ưu chi phí:** Sandbox không mạng, giới hạn ngân sách lượt/token, log trajectory, không truyền `.env` vào subprocess, và kịch bản kiểm thử offline.
