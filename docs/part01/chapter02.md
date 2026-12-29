# Chương 2: Công cụ & Thực thi (`travel_assistant` v2, Harness, MCP, Skills & HITL)

> **Dự án xuyên suốt Phần 1:** *Travel Assistant* (Trợ lý Du lịch Đà Lạt 3 ngày 2 đêm)  
> **Môi trường:** Python 3.12 (`uv`), `agentscope==2.0.13`, `mcp==2.4.1`, `DeepSeekChatModel` (`deepseek-chat`)  
> **Mã nguồn thực hành:** [`code/chapter02/`](../../code/chapter02/)

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 1, `travel_assistant` v1 đã biết đọc `preferences.md`, lọc nơi lưu trú mô phỏng và tính dự toán chi phí bên trong một vòng lặp ReAct hoàn chỉnh. Vòng lặp đó rất rõ ràng, nhưng ngay khi bước sang bài toán thực tế hơn, bốn lỗ hổng lớn lập tức lộ ra:

1. **Làm sao mở rộng công cụ có tác dụng phụ (lưu file kế hoạch, đặt phòng) mà không làm hỏng dữ liệu?** Chỉ kiểm tra kiểu JSON là chưa đủ: một chuỗi hợp lệ như `"../.env"` vẫn có thể thoát khỏi thư mục dữ liệu, còn bản lưu cũ có thể âm thầm ghi đè lên bản mới hơn đã được cập nhật trước đó.
2. **Làm sao sống sót qua lỗi tham số, lỗi mạng và "kết quả chưa rõ" (unknown outcome)?** Khi yêu cầu lưu file bị timeout đúng khoảnh khắc đĩa vừa ghi xong, gọi lại mù quáng có thể phá vỡ trạng thái; với thao tác đặt phòng, thử lại mà không có khóa định danh logic sẽ tạo ra hai đơn đặt trùng nhau.
3. **Làm sao nối dịch vụ bên ngoài (thời tiết, bản đồ) và kho quy trình nghiệp vụ mà không nhồi tất cả vào một `system_prompt` khổng lồ?** Ta cần giao thức chuẩn (**MCP**) cho năng lực bên ngoài và cơ chế nạp theo nhu cầu (**Agent Skills** — `SKILL.md`) cho hướng dẫn quy trình.
4. **Làm sao thu gọn số lượng tool gửi cho LLM và ngăn Agent tự ý thực thi thao tác nguy hiểm?** Ta cần nhóm công cụ động (**`ToolGroup` + `ResetTools`**) và động cơ phân quyền (**`PermissionEngine`** / **HITL** — *Human-in-the-Loop*).

Sau chương này, bạn sẽ sở hữu và hiểu tận gốc:

- **`travel_assistant` v2** xây trực tiếp bằng các primitive native của `agentscope==2.0.13` (không che API sau wrapper).
- **1 local StdIO MCP server** (`mcp_weather_server.py`) dùng `MCPServer` của `mcp==2.4.1`, kèm đối chiếu bảo mật `trust_annotations=False` vs `True`.
- **2 Agent Skill (`SKILL.md`)** nạp theo kiểu *progressive disclosure* (`vietnam-itinerary` và `budget-audit`).
- **5 bài thực hành đối chiếu (`lab2_1`–`lab2_5`)**, 11 kiểm thử offline (0 token) và 3 kịch bản live DeepSeek chạy thật cùng phân tích trace chi tiết.

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Agent Harness: tách rời "suy luận" khỏi "kiểm soát thực thi"

Trong [`how-agentic`](https://github.com/datawhalechina/how-agentic), **Agent Loop** chỉ là lõi điều phối lặp đi lặp lại (`model` → `run_tool` → nối kết quả). Mọi lớp bao quanh giúp vòng lặp vận hành an toàn, dễ mở rộng và kiểm toán được đều thuộc về **Agent Harness**:

- **Tool Registry (Sổ đăng ký công cụ):** Nguồn sự thật duy nhất giữ cả *mô tả + JSON Schema gửi cho LLM* lẫn *hàm thực thi phía chương trình*. Khi thêm công cụ mới, ta không còn phải sửa song song hai nơi rời rạc (danh sách `TOOLS` và chuỗi `if/elif` trong `run_tool`) — và tuyệt đối không phải đụng vào mã nguồn của vòng lặp.
- **Validation & Preconditions:** Tách bạch hai tầng kiểm tra độc lập:
  1. *Kiểm tra cú pháp / kiểu dữ liệu* (JSON Schema / Pydantic): tên trường, kiểu, giá trị tối thiểu, trường bắt buộc.
  2. *Kiểm tra điều kiện thực thi thực tế*: đường dẫn đã `resolve()` có còn nằm trong thư mục được phép không, `expected_version` có khớp hash hiện tại trên đĩa không.
- **Permission Gate (Chốt chặn quyền / HITL):** Phân tách *hành động LLM muốn gọi* với *hành động hệ thống cho phép chạy*. Một công cụ chỉ đọc danh sách phòng có thể được tự động duyệt; công cụ đặt phòng ghi dữ liệu hoặc thanh toán phải dừng lại xin xác nhận con người (`ASK`) hoặc bị từ chối khi chạy nền không người trực (`DENY`).
- **Execution & Recovery:** Bắt ngoại lệ, chuẩn hóa phản hồi có cấu trúc (`ok`, `error_type`, `message`, `invalid_fields`, `expected_schema`, `hint`), tuyệt đối không đổ stack trace nội bộ vào ngữ cảnh và không tự đoán lỗi timeout đồng nghĩa "chưa thực thi".

```mermaid
flowchart LR
    LLM["LLM đề xuất tool_call<br/>(id, name, arguments JSON)"] --> VIS{"1. check_tool_available?<br/>(basic + activated_groups)"}
    VIS -- "Không" --> ERR_VIS["AgentOrientedException<br/>(ToolGroupInactiveError / NotFound)"]
    VIS -- "Có" --> PARSE["2. Parse & Repair JSON<br/>(_json_loads_with_repair)"]
    PARSE --> JSV{"3. jsonschema.validate<br/>(input_schema)"}
    JSV -- "Sai schema" --> ERR_JS["AgentOrientedException<br/>(ERROR trước Permission/Middleware)"]
    JSV -- "Hợp lệ" --> PERM["4. PermissionEngine<br/>(deny → ask → read-only → tool → allow → mode)"]
    PERM -- "DENY" --> RES_DENY["ToolResultState.DENIED"]
    PERM -- "ASK" --> HITL["Chờ người dùng xác nhận (HITL)<br/>(DONT_ASK → đổi thành DENY)"]
    PERM -- "ALLOW" --> CALL["5. Toolkit.call_tool →<br/>ToolMiddlewareBase (RecoveryToolMiddleware)"]
    CALL --> VAL["6. ParamsBase.model_validate<br/>+ điều kiện thực thi (path/version/lock)"]
    VAL --> EXEC["Thực thi thật / MCP StdIO"]
    EXEC -- "Exception / ValidationError" --> REC["Chuẩn hóa ToolChunk ERROR<br/>(invalid_fields + hint, không traceback)"]
    EXEC -- "OK" --> OK["ToolChunk SUCCESS<br/>(gắn đúng tool_call_id)"]
    REC --> LOOP["Trả ToolResponse về Agent Loop"]
    OK --> LOOP
    ERR_VIS --> LOOP
    ERR_JS --> LOOP
    RES_DENY --> LOOP
```

### 2.2. Hai tầng kiểm tra & Khóa lạc quan (Optimistic Concurrency)

Một lỗi thiết kế phổ biến khi mới viết công cụ cho Agent là chỉ tin vào JSON Schema. Nhưng `{"filename": "../.env"}` vẫn là chuỗi khác rỗng hợp lệ (`minLength=1`), và `{"expected_version": "missing"}` vẫn là chuỗi hợp lệ dù tệp `itinerary.md` trên đĩa đã có phiên bản `05c497484c97`.

Giải pháp chuẩn từ `how-agentic` là cơ chế **khóa lạc quan theo hash nội dung**:

1. `read_plan("itinerary.md")` trả về cả nội dung lẫn `version` (12 ký tự đầu của SHA-256 trên nội dung UTF-8, hoặc `"missing"` nếu file chưa tồn tại).
2. `save_plan(name, text, expected_version)` bắt buộc giữ cùng một `threading.Lock` xuyên suốt chuỗi **đọc phiên bản hiện tại → so sánh → ghi file tạm cùng thư mục → `os.replace()` thay thế nguyên tử**.
3. Nếu không khớp, từ chối bằng `version_conflict` kèm `current_version` và hướng dẫn gọi `read_plan` để hợp nhất lại — tuyệt đối không ghi đè mù.

```mermaid
flowchart TD
    R["Agent gọi read_plan('itinerary.md')"] --> V0["Nhận nội dung + version='05c497484c97'"]
    V0 --> S["Agent gọi save_plan(..., expected_version)"]
    S --> LOCK["Vào threading.Lock nội tiến trình"]
    LOCK --> CMP{"current_version == expected_version?"}
    CMP -- "Khớp" --> TMP["Ghi tempfile cùng thư mục"]
    TMP --> REP["os.replace(tmp, target) nguyên tử"]
    REP --> OK["Trả ok=True + version mới ('f3ea45cb056f')"]
    CMP -- "Không khớp (đã bị sửa)" --> CONF["Từ chối: error='version_conflict'<br/>+ current_version + hint đọc lại"]
```

### 2.3. Liên kết `tool_call_id`, kết quả chưa rõ (Unknown Outcome) & Idempotency

Mọi phản hồi công cụ đều phải mang đúng **`tool_call_id`** của yêu cầu gốc — đặc biệt khi LLM gọi song song 3 tool trong cùng một lượt (như ta thấy ở Live 3A bên dưới). Tuy nhiên, `tool_call_id` **không phải** `idempotency_key`:

| Khái niệm | Phạm vi | Vai trò thực tế |
| --- | --- | --- |
| **`tool_call_id`** | 1 lượt gọi tool duy nhất | Ghép cặp phản hồi `tool_result` với đúng `tool_call` trong lịch sử tin nhắn. |
| **`idempotency_key`** | Xuyên suốt các lần thử lại của 1 thao tác logic | Cho phép phía thực thi nhận diện bản retry của cùng một yêu cầu (như đặt phòng) và trả lại đúng kết quả cũ (`SIM-0001`, `deduplicated: true`) thay vì thực thi trùng hai lần. |

Điểm then chốt với **kết quả chưa rõ (unknown outcome)**: một `ConnectionError` xảy ra *trước khi yêu cầu chạm tới server* và một `TimeoutError` xảy ra *sau khi server đã ghi đĩa xong nhưng rớt mạng lúc trả response* trông gần như giống hệt nhau từ phía Agent.

```mermaid
flowchart LR
    subgraph CaseA["Trường hợp A: Lỗi trước khi ghi"]
        A1["Gửi save_plan"] -- "X ConnectionError" --> A2["Chưa ghi đĩa<br/>exists = false"]
    end
    subgraph CaseB["Trường hợp B: Mất phản hồi sau khi ghi"]
        B1["Gửi save_plan"] --> B2["Đã ghi đĩa<br/>exists = true"]
        B2 -- "X TimeoutError" --> B3["Client nhận lỗi dù đã thành công!"]
    end
    A2 --> CHECK["Bước bắt buộc: Đọc lại trạng thái thực tế<br/>(read_plan) hoặc giữ nguyên idempotency_key"]
    B3 --> CHECK
```

Quy tắc an toàn là: **với thao tác không chỉ đọc (`is_read_only=False`), không bao giờ retry mù sau timeout.** Nếu ghi file cục bộ, gọi `read_plan()` để xác minh; nếu gọi API bên ngoài (thanh toán, đặt phòng, gửi email), phải có `idempotency_key` được lưu cùng giao dịch thực tế phía server.

### 2.4. MCP, Agent Skills và Tool Visibility: ba trục độc lập bổ sung nhau

| Cơ chế | Câu hỏi kiến trúc | Cách vận hành |
| --- | --- | --- |
| **MCP (Model Context Protocol)** | *Kết nối năng lực từ tiến trình/dịch vụ ngoài như thế nào?* | Chuẩn hóa bắt tay (`initialize`), khám phá (`tools/list`) và gọi hàm (`tools/call`) qua StdIO hoặc HTTP. |
| **Agent Skills (`SKILL.md`)** | *Tổ chức quy trình nghiệp vụ dài mà không phình `system_prompt`?* | **Progressive disclosure**: ban đầu chỉ đưa `<name>`, `<description>`, `<dir>` vào `system_prompt`; khi cần, Agent gọi tool `Skill` để đọc toàn văn `SKILL.md`. |
| **Tool Visibility (`ToolGroup` + `ResetTools`)** | *Mỗi lượt gọi LLM nên thấy bao nhiêu JSON Schema?* | Mặc định chỉ phơi bày nhóm `basic`; Agent chủ động gọi `reset_tools` để bật/tắt nhóm chuyên biệt (`trip_extras`, `booking`). |

MCP phân định rõ 3 loại nội dung server có thể cung cấp:

| Thành phần MCP | Vai trò | Dùng trong Chương 2? |
| --- | --- | --- |
| **Tools** | Hành động có thể thực thi (tra thời tiết, gợi ý đồ mang theo) | Có — nối thẳng vào `Toolkit` qua `MCPTool` |
| **Resources** | Dữ liệu chỉ đọc theo URI để host quyết định có đưa vào ngữ cảnh không | Chưa (sẽ tách riêng nếu cần nạp tài liệu lớn) |
| **Prompts** | Mẫu câu lệnh tái sử dụng có tham số | Chưa (đã dùng `SKILL.md` cho hướng dẫn quy trình) |

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent (Harness v2)
    participant SK as LocalSkillLoader / Skill
    participant TG as ToolGroup / ResetTools
    participant M as MCPClient (StdIO)
    participant S as mcp_weather_server.py

    Note over A,S: Giai đoạn 1 — Khởi tạo & Progressive Disclosure
    A->>S: spawn subprocess + initialize + tools/list
    S-->>A: get_weather_forecast (readOnlyHint=True)
    Note right of A: trust_annotations=False → bỏ qua hint tự khai báo<br/>PermissionEngine đòi Allowlist tường minh!
    A->>SK: list_skills(scan_subdir=True)
    SK-->>A: Chỉ gắn <name> + <description> vào system_prompt

    Note over U,S: Giai đoạn 2 — Thực thi theo nhu cầu
    U->>A: Lập lịch Đà Lạt tránh mưa & kiểm toán ngân sách
    A->>SK: Skill("budget-audit")
    SK-->>A: Toàn văn SKILL.md (1.114 ký tự)
    A->>M: mcp__dalat_weather__get_weather_forecast("Đà Lạt", 3)
    M->>S: JSON-RPC tools/call (qua stdin/stdout)
    S-->>M: Dự báo 3 ngày (simulated=True)
    M-->>A: ToolChunk SUCCESS
    A->>TG: reset_tools(trip_extras=True)
    TG-->>A: Mở khóa lookup_local_cafes / museum / transport
    A-->>U: Lịch trình + kiểm toán ngân sách + cảnh báo dữ liệu mô phỏng
```

Cần khắc ghi ba ranh giới an toàn từ `how-agentic`:
- **Thấy nội dung `SKILL.md` trong lịch sử ≠ Agent đã áp dụng nó** — luôn đối chiếu bằng tool calls thực tế và kết quả cuối.
- **Skill không cấp thêm quyền** — chữ viết trong `SKILL.md` không thể vượt qua `PermissionEngine` hay kiểm tra phiên bản trong `SavePlanTool`.
- **Schema ban đầu ngắn hơn ≠ tổng cả phiên rẻ hơn** — ta sẽ chứng minh bằng số đo token thật ở Mục 5.4!

---

## 3. Cầu nối sang Production: Tự viết từ đầu ↔ AgentScope 2.0.13

### 3.1. Bảng đối chiếu trực tiếp

Toàn bộ API dưới đây đã được **kiểm chứng trực tiếp trong `.venv` (`agentscope==2.0.13`, `mcp==2.4.1`)**:

| Cơ chế bản chất (`how-agentic`) | Bản tự viết Python thuần | Hiện thực trong `agentscope==2.0.13` |
| --- | --- | --- |
| Schema & lớp công cụ thống nhất | Dict JSON Schema + `ToolRegistry` viết tay | `ToolBase` + `ParamsBase` (tự xóa trường `title` khỏi JSON Schema cho gọn token) |
| Chuẩn hóa lỗi & gợi ý tự sửa | `try/except` cứng trong `execute()` | `ToolMiddlewareBase` (`on_tool_call` dạng onion async generator) gắn vào `ToolBase(middlewares=[...])` |
| Phục hồi tham số JSON lỗi khi stream | `json.loads` thủ công | `_json_loads_with_repair()` trong `Toolkit.call_tool()` (dùng `json_repair` best-effort, chặn `NaN`/`Infinity`) |
| Giao thức công cụ ngoài (StdIO/HTTP) | Tự quản lý `subprocess` + JSON-RPC | `MCPClient` + `StdioMCPConfig` / `HttpMCPConfig` → bọc thành `MCPTool` có tên `mcp__{name}__{sanitized_tool}` |
| Chặn MCP tự phong "chỉ đọc" | Kiểm tra allowlist thủ công | `MCPClient(trust_annotations=False)` — bỏ qua `readOnlyHint` tự khai báo từ server |
| Nạp quy trình `SKILL.md` theo nhu cầu | `register_skill` + đọc file tay | `LocalSkillLoader(directory, scan_subdir=True)` + `Skill` dataclass + built-in `SkillViewer` (tên tool gửi LLM: **`Skill`**) |
| Ẩn/hiện nhóm công cụ động | Biến `visible: set[str]` + `discover_tools` | `ToolGroup` + built-in `ResetTools` (tên tool gửi LLM: **`reset_tools`**, state-injected qua `state.tool_context.activated_groups`) |
| Kiểm soát quyền & HITL | Câu lệnh `if` rải rác trước khi chạy tool | `PermissionEngine` + `PermissionContext` + `PermissionRule` + 5 `PermissionMode` (`DEFAULT`, `ACCEPT_EDITS`, `EXPLORE`, `BYPASS`, `DONT_ASK`) + built-in external tool `AskUser` |

### 3.2. So sánh 3 loại Tool trong `agentscope==2.0.13`

| Lớp | Cách tạo | `is_state_injected` | `check_permissions()` mặc định | Khi nào nên dùng? |
| --- | --- | --- | --- | --- |
| **`FunctionTool`** | Bọc hàm Python thường, tự suy luận schema từ docstring + `Annotated` | Tùy chọn | `ASK` (nếu `permission=None`) | Công cụ nhỏ, nhanh gọn (Chương 1) |
| **`ToolBase` + `ParamsBase`** | Kế thừa lớp, định nghĩa `input_schema = Params.model_json_schema()`, tự viết `call()` & `check_permissions()` | Tùy chọn | Abstract (buộc khai báo tường minh!) | Công cụ production cần kiểm soát chặt schema, middleware, quyền và locking (Chương 2) |
| **`MCPTool`** | Tự sinh từ `MCPClient.list_tools()` | **Luôn `False`** (chặn lộ `AgentState` sang server ngoài) | `ALLOW` nếu `is_read_only=True` (bị ảnh hưởng bởi `trust_annotations`!), ngược lại `ASK` | Công cụ từ tiến trình/dịch vụ ngoài qua MCP |

### 3.3. Mổ xẻ 5 cơ chế nội bộ trong `.venv`

1. **Chuỗi Middleware kiểu "củ hành" (`agentscope/tool/_base.py`):**
   `ToolBase.__call__` ép gọi bằng **keyword arguments** (từ chối positional args để tránh rơi âm thầm) và thống nhất cả tool trả 1 `ToolChunk` lẫn async generator thành một stream `execute_chain(index=0, /, **chain_kwargs)`. Trong `RecoveryToolMiddleware`, chúng ta bọc đúng `next_handler(**input_kwargs)`:
   - Cho phép `asyncio.CancelledError` và `DeveloperOrientedException` đi thẳng qua (không nuốt tín hiệu hủy tác vụ hay lỗi lập trình).
   - Bắt `pydantic.ValidationError` → trích gọn `invalid_fields` (`field`, `type`, `message`) + `expected_schema` + `hint`.
   - Bắt `TypeError` / `ValueError` → giải thích gọn tham số sai kèm `hint`.
   - Bắt mọi `Exception` còn lại → **không rò rỉ traceback**, đồng thời phân biệt gợi ý theo `tool.is_read_only` (nếu là tool ghi, nhắc rõ *unknown outcome* và khuyên `read_plan` hoặc giữ nguyên `idempotency_key`).
   - *Ranh giới thực tế khi chạy qua `Agent._execute_tool_call` (`agentscope/agent/_agent.py:2610-2648`):*
     1. `self.toolkit.check_tool_available(...)` chạy **đầu tiên** (`ToolGroupInactiveError` / `ToolNotFoundError` → `AgentOrientedException` → `ToolResultState.ERROR`).
     2. `_json_loads_with_repair(tool_call.input, tool.input_schema)`.
     3. **`jsonschema.validate(parsed_input, tool.input_schema)`** — nếu sai kiểu hoặc thiếu trường so với schema, `Agent` ném `AgentOrientedException` và trả `ToolResultState.ERROR` (`"Input validation failed for tool ..."`) **trước cả `PermissionEngine` lẫn `RecoveryToolMiddleware`!** (Riêng `AskUser` chạy thêm `AskUserParams.model_validate`).
     4. `PermissionEngine.check_permission(...)`.
     5. Chỉ khi quyết định là `ALLOW`, `Toolkit.call_tool()` mới chạy tới `ToolMiddlewareBase` (`RecoveryToolMiddleware`) và `ParamsBase.model_validate` bên trong `call()`.
     - *Do đó:* `Agent` chặn trước các lỗi sai JSON Schema; còn `RecoveryToolMiddleware` gánh toàn bộ lỗi nghiệp vụ/Pydantic vượt ngoài JSON Schema, ngoại lệ runtime, lỗi kết nối MCP/IO, **và** cả lỗi sai kiểu/thiếu trường khi gọi trực tiếp qua `Toolkit.call_tool()` (như trong Lab 2-1, Lab 2-2 và unit test offline).

2. **6 bước đánh giá & khác biệt 5 `PermissionMode` (`agentscope/permission/_engine.py:213-599`):**
   Trong `PermissionMode.DEFAULT`, thứ tự ưu tiên là bất biến:
   1. `deny_rules` → `DENY` *(luôn thắng ở mọi mode)*.
   2. `ask_rules` → `ASK` *(chặn cả đường tắt read-only ở Bước 3!)*.
   3. Read-only fast path (`await tool.check_read_only(tool_input)`) → `ALLOW`.
   4. `await tool.check_permissions(tool_input, context)` → `ALLOW` / `DENY` / safety `ASK` (`bypass_immune=True` không bị `allow_rules` ghi đè ở `DEFAULT`/`ACCEPT_EDITS`).
   5. `allow_rules` → `ALLOW`.
   6. Fallback theo mode (`DEFAULT` → `ASK`, `ACCEPT_EDITS` → `ASK`, `EXPLORE` → `DENY`, `DONT_ASK` → `DENY`, `BYPASS` → `ALLOW`).

   | `PermissionMode` | Bước 1 (`deny_rules`) & 2 (`ask_rules`) | Bước 3 (read-only) | Bước 4 (`tool.check_permissions`) | Bước 5 (`allow_rules`) | Bước 6 (fallback) |
   | --- | --- | --- | --- | --- | --- |
   | **`DEFAULT`** | Áp dụng đủ (`DENY` / `ASK`) | `ALLOW` | Áp dụng đủ (kể cả safety `ASK`) | `ALLOW` | `ASK` |
   | **`EXPLORE`** | Áp dụng đủ (`DENY` / `ASK`) | `ALLOW` | **Bỏ qua** (không gọi) | **Bỏ qua** (không thể tự cấp quyền ghi) | `DENY` |
   | **`DONT_ASK`** | `deny` → `DENY`; **`ask` → đổi thành `DENY`** | `ALLOW` | Áp dụng (`safety ASK` → **đổi thành `DENY`**) | `ALLOW` | `DENY` |
   | **`BYPASS`** | Áp dụng đủ (vẫn tôn trọng `ask_rules`!) | `ALLOW` | `ALLOW`/`DENY` giữ nguyên; **bỏ qua mọi `ASK` kể cả `bypass_immune=True`** | `ALLOW` | `ALLOW` |

   - *Hệ quả thực chiến:* Vì Bước 3 chạy **trước** Bước 5, việc thêm `PermissionRule(ALLOW)` cho một tool `is_read_only=True` là thừa; ngược lại, nếu muốn tắt tự động duyệt cho tool chỉ đọc (`auto_approve_readonly=False`), `build_permission_engine` **phải** ghi thêm `ask_rules` ở Bước 2. Còn `ACCEPT_EDITS` giống `DEFAULT` nhưng các tool tệp (`Write`/`Edit`...) tự trả `ALLOW` ở Bước 4 cho đường dẫn nằm trong thư mục làm việc.

3. **Cảnh báo bảo mật mặc định của `MCPClient` (`agentscope/mcp/_mcp_client.py`):**
   **`trust_annotations` mặc định là `True`!** Khi giữ mặc định, bất kỳ MCP server nào tự gắn `ToolAnnotations(read_only_hint=True)` đều được `MCPTool` tin tưởng gán `self.is_read_only = True`, kéo theo Bước 3 tự động `ALLOW` ở mọi mode — kể cả `EXPLORE` và `DONT_ASK`! Đặt `trust_annotations=False` buộc hệ thống bỏ qua annotation tự khai báo và đòi `PermissionRule` allowlist tường minh. Ngoài ra:
   - **`MCPClient`** khai báo trường bắt buộc `is_stateful` (không nằm trên `StdioMCPConfig`) và kiểm tra trong `MCPClient.model_post_init`: với kết nối STDIO MCP (`mcp_config.type == "stdio_mcp"`), bắt buộc truyền `is_stateful=True` (nếu `False` sẽ ném `ValueError`).
   - `MCPClient.name` phải khớp regex `^[a-zA-Z0-9_-]+$`, và tên tool phía server nếu có dấu chấm/hai chấm sẽ bị thay bằng `"x"` để tránh va chạm ký tự phân cách `__`.

4. **Thay đổi quan trọng của `mcp==2.4.1`:**
   Rất nhiều ví dụ cũ trên mạng vẫn viết `from mcp.server.fastmcp import FastMCP`, nhưng với `mcp>=2.0` trong `.venv`, lớp này đã đổi tên thành **`from mcp.server.mcpserver import MCPServer`**, còn annotation dùng `ToolAnnotations(read_only_hint=True)` (tên trường snake_case, alias camelCase `readOnlyHint`). Đồng thời, **StdIO transport chiếm trọn `stdout`** — mọi lệnh `print()` debug ra `stdout` sẽ làm hỏng khung bản tin JSON-RPC.

5. **Cách `Skill` và `reset_tools` nối vào `Agent`:**
   Trong `Agent._get_system_prompt()`, framework tự gọi `self.toolkit.get_skill_instructions(self.state.tool_context.activated_groups)` và nối khối `<agent-skills>` vào cuối system prompt. Khi LLM gọi `Skill(skill="budget-audit")`, built-in `SkillViewer` kiểm tra `activated_groups` rồi trả `target_skill.markdown` như một `ToolChunk`. Tương tự, `ResetTools` (`reset_tools`) có `is_state_injected=True` nên nhận trực tiếp `_agent_state` và **thay thế toàn bộ** `activated_groups` (tham số boolean là *trạng thái đích*, không phải cộng dồn!).

> **Ghi chú về `AskUser`:** `agentscope.tool.AskUser` là `is_external_tool = True` (không tự thực thi, chỉ trả câu hỏi dạng trắc nghiệm kèm `AskUserMetadata` để UI/ứng dụng bên ngoài trả lời). Chương 2 kiểm chứng tầng chặn `ASK` và chuyển đổi `ASK → DENY` ở `DONT_ASK`; quy trình tạm dừng/khôi phục bền vững chờ người dùng quay lại sẽ được nối hoàn chỉnh ở Chương 10.

---

## 4. Thực hành từng bước với Code thật

### 4.1. Sơ đồ tổ chức `code/chapter02/`

| Đường dẫn | Vai trò |
| --- | --- |
| [`data/`](../../code/chapter02/data/) | Dữ liệu tự chứa (`preferences.md`, `constraints.md`) + 2 skill `skills/vietnam-itinerary/SKILL.md` và `skills/budget-audit/SKILL.md`. |
| [`mcp_weather_server.py`](../../code/chapter02/mcp_weather_server.py) | Local StdIO MCP server (`MCPServer("dalat-weather")`) cung cấp `get_weather_forecast` và `get_packing_checklist` mô phỏng. |
| [`travel_assistant/harness.py`](../../code/chapter02/travel_assistant/harness.py) | `RecoveryToolMiddleware`, 9 công cụ `ToolBase`+`ParamsBase` chia làm 3 nhóm (`basic`, `trip_extras`, `booking`), `build_harness_toolkit`, `build_permission_engine`, `estimate_schema_tokens`. |
| [`travel_assistant/main.py`](../../code/chapter02/travel_assistant/main.py) | `create_weather_mcp_client`, `create_harness_agent`, `run_harness_request` và CLI (`--use-mcp`, `--full-tools`, `--console`, `--dump-trace`). |
| [`labs/lab2_1_validation.py`](../../code/chapter02/labs/lab2_1_validation.py) | Thử nghiệm validation `ParamsBase` vs `path_rejected` vs `version_conflict` + đọc lại hợp nhất (offline). |
| [`labs/lab2_2_error_recovery.py`](../../code/chapter02/labs/lab2_2_error_recovery.py) | Thử nghiệm mất phản hồi sau ghi vs lỗi trước ghi + `idempotency_key` (offline). |
| [`labs/lab2_3_mcp_connection.py`](../../code/chapter02/labs/lab2_3_mcp_connection.py) | Bắt tay StdIO MCP, đối chiếu `trust_annotations=False` vs `True` (hỗ trợ `--live`). |
| [`labs/lab2_4_skill_adoption.py`](../../code/chapter02/labs/lab2_4_skill_adoption.py) | Kiểm tra progressive disclosure với `LocalSkillLoader` & công cụ `Skill` (hỗ trợ `--live`). |
| [`labs/lab2_5_tool_visibility.py`](../../code/chapter02/labs/lab2_5_tool_visibility.py) | Đo token JSON Schema (`cl100k_base`) & so sánh trace DeepSeek full vs `ToolGroup` (hỗ trợ `--live`). |
| [`tests/`](../../code/chapter02/tests/) | 11 test offline (`test_ch02_offline.py`) + 3 kịch bản live DeepSeek (`test_ch02_live.py`). |

### 4.2. Trích đoạn cài đặt cốt lõi (không che API AgentScope)

Để thấy rõ cách các primitive ghép với nhau mà không cần mở nhiều tệp cùng lúc, dưới đây là 3 mảnh ghép chính trong `code/chapter02/`:

**1) `RecoveryToolMiddleware.on_tool_call` ([`harness.py`](../../code/chapter02/travel_assistant/harness.py)):**

```python
class RecoveryToolMiddleware(ToolMiddlewareBase):
    async def on_tool_call(self, tool, input_kwargs, next_handler):
        schema_hint = _compact_schema_hint(getattr(tool, "input_schema", None))
        try:
            async for chunk in next_handler(**input_kwargs):
                yield chunk
        except (asyncio.CancelledError, DeveloperOrientedException):
            raise
        except ValidationError as exc:
            invalid_fields = [
                {"field": ".".join(str(p) for p in err["loc"]), "type": err["type"], "message": err["msg"]}
                for err in exc.errors()
            ]
            yield _json_chunk(
                {
                    "ok": False,
                    "error_type": "validation_error",
                    "tool_name": tool.name,
                    "invalid_fields": invalid_fields,
                    "expected_schema": schema_hint,
                    "hint": "Kiểm tra lại các trường trong `invalid_fields` và `expected_schema`...",
                },
                is_error=True,
                metadata={"recovered_by": "RecoveryToolMiddleware", "error_type": "validation_error"},
            )
```

Điểm đắt giá nằm ở dòng `except (asyncio.CancelledError, DeveloperOrientedException): raise`: middleware phục hồi lỗi *người dùng/mô hình/dịch vụ*, nhưng tuyệt đối không nuốt tín hiệu hủy tác vụ bất đồng bộ hay lỗi lập trình.

**2) `SavePlanTool` — khóa lạc quan + ghi nguyên tử ([`harness.py`](../../code/chapter02/travel_assistant/harness.py)):**

```python
with self._lock:
    current = _file_snapshot(target)
    if current["version"] != params.expected_version:
        return _json_chunk(
            {
                "ok": False,
                "error": "version_conflict",
                "current_version": current["version"],
                "hint": "Hãy gọi `read_plan` để đọc nội dung mới nhất, hợp nhất thay đổi rồi lưu lại.",
            },
            is_error=True,
        )
    fd, tmp_name = tempfile.mkstemp(prefix=".plan_", suffix=".tmp", dir=str(target.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
        tmp_file.write(params.text)
    os.replace(tmp_name, target)
```

**3) Local StdIO `MCPServer` (SDK 2.x) và `MCPClient(trust_annotations=False)` ([`mcp_weather_server.py`](../../code/chapter02/mcp_weather_server.py), [`main.py`](../../code/chapter02/travel_assistant/main.py)):**

```python
# Phía server (mcp==2.4.1 — không dùng FastMCP của bản 1.x; không print ra stdout!)
server = MCPServer("dalat-weather")

@server.tool(
    annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
)
def get_weather_forecast(city: str, days: int = 3) -> dict[str, Any]:
    ...

# Phía client (agentscope==2.0.13 — chủ động tắt tin tưởng annotation tự khai báo)
MCPClient(
    name="dalat_weather",
    is_stateful=True,
    trust_annotations=False,
    mcp_config=StdioMCPConfig(command=sys.executable, args=[str(MCP_WEATHER_SCRIPT)]),
)
```

### 4.3. Lệnh chạy kiểm thử và 5 bài lab

```bash
# 1. Kiểm thử offline (0 token)
uv run pytest code/chapter02/tests/test_ch02_offline.py -v

# 2. Toàn bộ kiểm thử offline + 3 kịch bản live DeepSeek
uv run pytest code/chapter02/tests/ -v -s

# 3. Chạy 5 bài thực hành đối chiếu (mặc định offline; thêm --live cho lab 2-3..2-5)
uv run python -m chapter02.labs.lab2_1_validation
uv run python -m chapter02.labs.lab2_2_error_recovery
uv run python -m chapter02.labs.lab2_3_mcp_connection
uv run python -m chapter02.labs.lab2_4_skill_adoption
uv run python -m chapter02.labs.lab2_5_tool_visibility

# 4. Chạy Travel Assistant v2 có kết nối local StdIO MCP weather server
uv run python -m chapter02.travel_assistant.main --use-mcp --dump-trace
```

---

## 5. Phân tích Trace & Kết quả thực nghiệm thật

Mọi con số dưới đây được ghi nhận trực tiếp từ môi trường Python 3.12 (`uv`), `agentscope==2.0.13`, `mcp==2.4.1` và DeepSeek API (`deepseek-chat`).

### 5.1. Tổng hợp kết quả 5 bài lab offline (0 token)

| Lab | Thử nghiệm cụ thể | Đầu ra thực tế ghi nhận |
| --- | --- | --- |
| **Lab 2-1** | `read_travel_doc("../.env")` | `{"ok": false, "error": "path_rejected"}` (bị chặn sau `.resolve()` + `is_relative_to()`). |
| **Lab 2-1** | `save_plan` thiếu `expected_version` | `RecoveryToolMiddleware` bắt `ValidationError`, trả `invalid_fields: [{"field": "expected_version", "type": "missing", "message": "Field required"}]` + `expected_schema`. |
| **Lab 2-1** | Ghi v1 → ghi đè với `"missing"` → đọc lại hợp nhất v2 | v1 nhận hash `05c497484c97`; lượt ghi đè cũ bị chặn `version_conflict` (file giữ nguyên); bản hợp nhất v2 nhận hash `f3ea45cb056f`. |
| **Lab 2-2** | `flaky_save_after_write` (`TimeoutError` sau ghi) vs `flaky_save_before_write` (`ConnectionError` trước ghi) | Cả hai trả cùng `error_type: "runtime_error"` kèm gợi ý kiểm tra lại trạng thái, nhưng đĩa lần lượt là **`file_actually_exists_on_disk: true`** và **`false`**. |
| **Lab 2-2** | `book_stay_simulated` gọi 2 lần cùng `idempotency_key="dalat-trip-2026-01"` | Lần 1: `SIM-0001`, `deduplicated: false`; lần 2: `SIM-0001`, `deduplicated: true`. |
| **Lab 2-3** | `MCPClient` → `mcp_weather_server.py` (`readOnlyHint=True`) | `trust_annotations=False`: `is_read_only=false` → không allowlist là **`ask`**, có allowlist là **`allow`**. `trust_annotations=True`: `is_read_only=true` → tự **`allow`** dù không có allowlist! |
| **Lab 2-4** | `LocalSkillLoader(scan_subdir=True)` + tool `Skill` | Khối tóm tắt gắn vào `system_prompt` cho cả 2 skill dài **982 ký tự**; chỉ khi gọi `Skill("budget-audit")`, thân bài dài **1.114 ký tự** mới đi vào ngữ cảnh. |

*Trích mẫu JSON thật từ `Lab 2-1` (`missing_field`):*

```json
{
  "ok": false,
  "error_type": "validation_error",
  "tool_name": "save_plan",
  "message": "Tham số không khớp với ràng buộc Pydantic của công cụ.",
  "invalid_fields": [{"field": "expected_version", "type": "missing", "message": "Field required"}],
  "expected_schema": {
    "required": ["text", "expected_version"],
    "properties": {
      "name": {"type": "string", "minLength": 1},
      "text": {"type": "string", "minLength": 1},
      "expected_version": {"type": "string", "minLength": 1}
    }
  },
  "hint": "Kiểm tra lại các trường trong `invalid_fields` và `expected_schema`, bổ sung trường còn thiếu hoặc đổi đúng kiểu/khoảng giá trị rồi gọi lại."
}
```

### 5.2. Live 1: Tự sửa tham số nhờ `RecoveryToolMiddleware`

Khi người dùng gọi `quote_stay_strict` với `"Mộc Garden Homestay"` và `"vnđ"`, lần 1 ném `ValueError`. Middleware bắt gọn, trả `error_type: "value_error"` kèm `message`, `expected_schema` và `hint`. DeepSeek tự sửa ở ngay lượt kế tiếp thành `{"stay_code": "stay-p4-moc", "currency": "VND", "nights": 2}` và nhận tổng tiền `1.240.000 VND`:

| Chỉ số | Giá trị |
| --- | --- |
| `turns` / Tool calls | `3` / `quote_stay_strict` (`error`) → `quote_stay_strict` (`success`, `total=1240000`) |
| Tokens | Input `2,574` \| Output `377` \| Cache hit `1,536` (**59.7%**) \| Cache miss `1,038` |
| Độ trễ | `2,161.9 ms` |
| Chuỗi sự kiện (đã ẩn delta) | `reply_start → hint_block → model_call_start → tool_call → model_call_end → tool_result (error) → model_call_start → tool_call → model_call_end → tool_result (success) → model_call_start → model_call_end → reply_end` |

*Nhận xét:* Thông điệp lỗi càng cấu trúc rõ (`invalid_fields`/`message` + `expected_schema` + `hint`), số lượt retry càng nhỏ — ở đây chỉ mất đúng 1 nhịp tự sửa, không sập vòng lặp và không lộ stack trace.

### 5.3. Live 2: Local StdIO MCP Server điều chỉnh lịch trình theo thời tiết mưa chiều

Kết nối `mcp_weather_server.py` qua `StdioMCPConfig` (`trust_annotations=False`, allowlist tường minh cho 2 tool thời tiết):

| Bước | Hành động của Agent | Kết quả & tác động lên lịch trình |
| --- | --- | --- |
| Lượt 1 | Gọi song song `read_travel_doc("preferences.md")` và `mcp__dalat_weather__get_weather_forecast({"city": "Đà Lạt", "days": 3})` | Phát hiện Ngày 1 (65% mưa sau 14:00) và Ngày 2 (55% mưa chiều) đều có `afternoon_rain_risk: true`. |
| Lượt 2 | **Tự chủ gọi `reset_tools({"trip_extras": true})`** | Mở khóa nhóm công cụ mở rộng vì cần gợi ý địa điểm trong nhà trú mưa chiều. |
| Lượt 3 | Gọi song song `lookup_museum_hours({})` và `lookup_local_cafes({"quiet_only": true, "indoor_friendly": true})` | Lấy Ga Đà Lạt, Dinh Bảo Đại III, Bảo tàng Lâm Đồng, Lặng Coffee và Thông Nắng Roastery. |
| Lượt 4 | Tổng hợp lịch trình Đà Lạt 3 ngày | Đưa hồ/rừng thông lên buổi sáng, chuyển cà phê đọc sách/kiến trúc lịch sử sang buổi chiều, giữ cảnh báo dữ liệu mô phỏng và mốc rời trung tâm trước 16:00 Ngày 3. |

- **Số liệu:** `turns=4`, `input_tokens=15,848`, `output_tokens=1,288`, `cache_hit=9,856` (**62.2%**), `cache_miss=5,992`, `elapsed=5,796.1 ms`.

### 5.4. Live 3A vs 3B: `Skill` + Đối chiếu `ToolGroup` (`ResetTools`) vs Full Catalog

**Kích thước JSON Schema gửi kèm LLM (`cl100k_base`, Lab 2-5):**

| Cấu hình | Số tool | Tool schema tokens | So với Full |
| --- | --- | --- | --- |
| `full_catalog_no_groups` (không có `reset_tools`) | 10 | **1,617** | 0% |
| `grouped_initial_basic_only` (lúc khởi đầu) | 7 | **1,313** | **−18.8% (−304)** |
| `grouped_after_trip_extras` (sau khi bật `trip_extras`) | 10 | **1,700** | +5.1% (+83) |
| `grouped_after_all_groups` (bật cả `trip_extras` + `booking`) | 11 | **1,945** | +20.3% (+328) |

**So sánh hai lần chạy cùng một prompt trên DeepSeek (`budget-audit` + `estimate_budget` + gợi ý quán cà phê trú mưa):**

> *Nguồn trace:* Bảng Live 3A vs 3B dưới đây được ghi nhận từ `uv run pytest code/chapter02/tests/test_ch02_live.py -k skill_loading -v -s` (prompt yêu cầu nạp `budget-audit`, chạy `estimate_budget` và gợi ý quán cà phê trú mưa). Lệnh `uv run python -m chapter02.labs.lab2_5_tool_visibility --live` dùng một prompt khác gọn hơn (chỉ gợi ý quán cà phê trú mưa + phương án di chuyển sân bay Liên Khương về trung tâm), nên số lượt và danh sách tool call thực tế sẽ khác bảng này.

| Chỉ số | Live 3A: Full Catalog | Live 3B: Grouped (`ResetTools`) |
| --- | --- | --- |
| Số lượt gọi LLM (`turns`) | **2** | 4 |
| Thứ tự gọi tool | `Skill` + `estimate_budget` + `lookup_local_cafes` (song song lượt 1) | `Skill` + `estimate_budget` → `reset_tools` → `lookup_local_cafes` |
| Input tokens | **6,871** | 14,110 (2.05×) |
| Output tokens | **688** | 785 |
| Cache hit tokens | 3,968 (57.7%) | 11,136 (**78.9%**) |
| **Cache miss tokens** | **2,903** | **2,974** (gần ngang nhau!) |
| Thời gian chạy | **2,534.2 ms** | 3,768.4 ms |
| Tuân thủ `budget-audit` | Đạt (`3.090.000đ`, xác minh `nights = days − 1`, quỹ dự phòng `1.410.000đ` >= `450.000đ`) | Đạt tương tự |

**Kết luận thực nghiệm:**
1. Với danh mục nhỏ (~10 tool) mà tác vụ chắc chắn cần nhóm phụ, **Full Catalog thắng đậm** về cả số lượt (`2` vs `4`), độ trễ (`2.53s` vs `3.77s`) và tổng input tokens (`6,871` vs `14,110`). Bản thân schema của `reset_tools` cũng chiếm chỗ khiến `grouped_after_trip_extras` (1,700) còn nặng hơn Full (1,617).
2. Nhờ **Prefix Cache của DeepSeek**, lượng token *cache miss* gần như bằng nhau (`2,903` vs `2,974`) — ta sẽ giải phẫu sâu cơ chế KV/Prefix Cache này ở Chương 3.
3. **`ToolGroup` chỉ thực sự lời khi:** danh mục lớn (hàng chục công cụ), đa số lượt chạy chỉ dùng nhóm `basic`, hoặc cần giấu mặc định các nhóm có tác dụng phụ rủi ro như `booking` để tránh gọi nhầm.

---

## 6. Góc nhìn Production & Bẫy thường gặp

### Checklist triển khai thực tế
- [ ] **Phân tách tầng validation:** Dùng `ParamsBase` cho schema, kiểm tra `.resolve()` + `is_relative_to()` cho đường dẫn tệp, và `expected_version` cho ghi file.
- [ ] **Phân tách lỗi & unknown outcome:** Mọi tool ghi dữ liệu phải có cơ chế đọc lại trạng thái thực tế hoặc `idempotency_key` gắn với giao dịch DB.
- [ ] **Khóa chặt MCP:** Đặt `trust_annotations=False` cho mọi server bên ngoài; cấp `ALLOW` rule theo danh sách tên tool đã kiểm duyệt; đóng kết nối trong `try ... finally`.
- [ ] **Giữ sạch `stdout` với StdIO MCP:** Không dùng `print()` để debug trong tiến trình server; luôn ghi log sang `sys.stderr` hoặc file.
- [ ] **An toàn tác vụ chạy nền:** Dùng `PermissionMode.DONT_ASK` (chuyển `ASK` → `DENY`), tuyệt đối tránh `BYPASS` bên ngoài sandbox.
- [ ] **Quyết định `ToolGroup` bằng số đo:** So sánh `turns`, `input_tokens`, `cache_miss_tokens` và `elapsed_ms` trên tập prompt đại diện trước khi chia nhóm vụn vặt.

### Các bẫy thường gặp
- **Dùng `BYPASS` nhầm cho cron job:** `PermissionMode.BYPASS` bỏ qua cả những safety `ASK` gắn cờ `bypass_immune=True` (như ghi vào `~/.bashrc` hay lệnh nguy hiểm). Chỉ dùng `BYPASS` trong container/VM đã cô lập hoàn toàn (Chương 10).
- **Ngộ nhận `threading.Lock` bảo vệ đa tiến trình:** `SavePlanTool` chỉ khóa an toàn giữa các task trong **một process Python** và chống file cụt nhờ `os.replace`. Khi chạy nhiều container/worker, phải chuyển sang transaction DB hoặc conditional write (ETag trên S3/GCS).
- **Giới hạn lưu trữ trong RAM & thiếu `fsync` của bản demo:** `BookStayTool._store` chỉ lưu trong bộ nhớ tiến trình (restart process sẽ mất các `idempotency_key` cũ; production cần lưu Redis hoặc ràng buộc unique trong SQL). Ngoài ra, `os.replace` đảm bảo đổi tên nguyên tử trong filesystem nhưng chưa gọi `fsync` lên file tạm và thư mục cha, nên chưa bảo toàn tuyệt đối nếu mất điện đột ngột.
- **Đóng `MCPClient` quá sớm sau `list_tools()`:** Sau khi lấy danh sách tool, mọi lệnh `tools/call` vẫn cần dùng chung phiên StdIO đó. Luôn giữ client kết nối đến hết vòng lặp `Agent`.
- **Viết `FastMCP` trên `mcp>=2.0`:** Gây `ModuleNotFoundError: No module named 'mcp.server.fastmcp'`; đổi sang `from mcp.server.mcpserver import MCPServer`.

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tổng kết 6 ý cốt lõi
1. **Agent Harness** tách biệt vòng lặp suy luận với sổ đăng ký tool, kiểm tra tham số, phân quyền, middleware và phục hồi lỗi.
2. **`ParamsBase` chỉ chặn sai kiểu/thiếu trường**; các điều kiện nghiệp vụ (chống path traversal, khóa lạc quan `expected_version`) phải kiểm tra bên trong hàm thực thi.
3. **`tool_call_id` ≠ `idempotency_key`**: một cái ghép cặp phản hồi trong 1 lượt, một cái khử trùng lặp xuyên suốt các lần retry của thao tác ghi.
4. **Lỗi timeout là trạng thái chưa rõ (unknown outcome)**: phải đọc lại trạng thái thực tế hoặc dùng `idempotency_key`, không được retry mù.
5. **MCP (`MCPServer` 2.x + `MCPClient`), Skills (`LocalSkillLoader`) và `ToolGroup` (`ResetTools`)** là ba trục độc lập có thể bật riêng hoặc kết hợp trong cùng một `Agent` loop.
6. **`ToolGroup` giảm token schema lượt đầu (−18.8%) nhưng không tự động rẻ hơn cả phiên**; luôn kiểm chứng bằng trace thật (`turns`, `input_tokens`, `cache_hit_tokens`, `elapsed_ms`).

### Câu hỏi tư duy tự kiểm tra
1. Trong `agentscope==2.0.13`, vì sao thêm một `PermissionRule(behavior=ALLOW)` cho tool read-only là dư thừa, nhưng nếu muốn ép nó phải hỏi xác nhận (`ASK`) thì lại **phải** dùng `ask_rules` thay vì dựa vào `tool.check_permissions()`?
2. Nếu một MCP server độc hại tự gắn `ToolAnnotations(read_only_hint=True)` cho tool `delete_database`, điều gì xảy ra với `MCPClient` cấu hình mặc định vs `trust_annotations=False`?
3. Tại sao trong `Lab 2-2`, `TimeoutError` sau khi ghi đĩa và `ConnectionError` trước khi ghi đĩa đòi hỏi cùng một bước đầu tiên trước khi quyết định thử lại?
4. Dựa vào bảng số liệu Live 3A vs 3B, khi nào bạn chọn `include_groups=False` và khi nào chọn `include_groups=True`?
5. Khi `Agent` gọi `Skill("vietnam-itinerary")` thành công, bằng chứng nào trong `TraceSummary` và file kết quả mới thực sự chứng minh Agent đã *áp dụng* quy trình đó chứ không chỉ *đọc qua*?

### Tài liệu tham khảo
- [`datawhalechina/how-agentic` — Chương 2 (`docs/zh/part01/chapter02.md`)](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part01/chapter02.md)
- [Model Context Protocol Specification (2025-11-25)](https://modelcontextprotocol.io/specification/2025-11-25) & [MCP Python SDK v2 Migration Guide](https://py.sdk.modelcontextprotocol.io/v2/migration/#fastmcp-renamed-to-mcpserver)
- [Agent Skills Open Format](https://agentskills.io/home)
- [Anthropic — Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [AWS Builders' Library — Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)
- Mã nguồn `agentscope==2.0.13` đã đối chiếu trực tiếp trong `.venv`: `agentscope/tool/{_base,_toolkit,_tool_group,_adapters}.py`, `agentscope/tool/_builtin/{_meta,_skill,_ask_user}.py`, `agentscope/mcp/{_config,_mcp_client}.py`, `agentscope/skill/_local_loader.py`, `agentscope/permission/_engine.py`.
