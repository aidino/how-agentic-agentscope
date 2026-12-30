---
name: agentscope_codegen
description: Quy tắc sinh bộ mã Standalone 100% (agent.py, tools.py, test_offline.py) đúng API agentscope==2.0.13, không phụ thuộc nội bộ repo.
---

# Quy tắc Sinh mã Standalone (`agentscope_codegen`)

Áp dụng bắt buộc mỗi khi sinh `agent.py`, `tools.py` và `test_offline.py` trong thư mục blueprint.

## 1. Hợp đồng Standalone 100% (1A)

- **CHỈ** được import `agentscope.*` (`agentscope==2.0.13`), thư viện chuẩn Python (`stdlib`) và gói PyPI phổ thông (vd `pydantic`, `pytest`).
- **TUYỆT ĐỐI KHÔNG** import `shared.*`, `chapter01.*`..`chapter10.*`, hoặc `final_project.*`. Bộ mã phải chạy được độc lập khi copy sang repo khác (và sandbox `bwrap` cố ý không mount `code/`).
- Tự viết hàm factory mô hình gọn (~15–20 dòng) ngay trong `agent.py` để chuyển giữa server local OpenAI-compatible (`OpenAIChatModel` + `OpenAICredential`) và DeepSeek (`DeepSeekChatModel` + `DeepSeekCredential`) qua biến môi trường.

## 2. API `agentscope==2.0.13` hợp lệ vs API cũ bị cấm

- **Dùng đúng API thật `2.0.13`:** `Agent`, `ReActConfig`, `ModelConfig`, `Toolkit`, `ToolBase`, `ParamsBase`, `FunctionTool`, `PermissionEngine`, `PermissionRule`, `PermissionBehavior`, `ReplyBudgetControlMiddleware`, `OpenAIChatModel`, `OpenAICredential`, `DeepSeekChatModel`, `DeepSeekCredential`, `OpenAIChatFormatter` *(tồn tại hợp lệ trong 2.0.13, dùng tốt cho mock model trong `test_offline.py`)*.
- **CẤM dùng các API v0/v1 không tồn tại:** `agentscope.agents`, `InMemoryMemory`, `agentscope.init`, `ReActAgent`, `DialogAgent`, `ServiceToolkit`, `ModelWrapperBase`, `agentscope.pipelines`.
- Chỉ gọi biểu tượng có trong `ApiSymbolIndex.agentscope_api` được cấp cho bước sinh mã.

## 3. An toàn công cụ & Tối giản cho production

- Mọi `ToolBase` / tool đọc trạng thái (inspect, ping, fetch log) phải đánh dấu `is_read_only = True`; mọi hành động thay đổi trạng thái (restart, write, delete, ssh exec) tách riêng tool, kiểm tra đầu vào chặt chẽ và khóa qua `PermissionEngine` (`ask` hoặc `deny` mặc định).
- **Không** dùng `subprocess(..., shell=True)` với dữ liệu người dùng; **không** đọc `.env` hay in khóa API; dùng mock/probe an toàn cho tác vụ kết nối server thật.
- Gắn `ReplyBudgetControlMiddleware` (hoặc `max_iters` rõ ràng) để chặn vòng lặp runaway.

## 4. Kiểm thử offline (`test_offline.py`)

- Viết kiểm thử `pytest` chạy **không cần GPU, mạng hay API key**.
- Tạo lớp mock kế thừa `agentscope.model.ChatModelBase` (kết hợp `OpenAIChatFormatter` nếu cần) trả phản hồi cố định / tool call để kiểm chứng trọn vòng chạy `Agent`, công cụ read-only và chốt chặn `PermissionEngine`.
- Mọi symbol công khai nhắc đến trong `BLUEPRINT.md` phải khớp tên thật trong `agent.py` / `tools.py`.
