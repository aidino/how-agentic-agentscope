# Chương 1: Nhận thức về Agent (`travel_assistant` v1 & Event-Driven Agent Loop)

> **Dự án xuyên suốt Phần 1:** *Travel Assistant* (Trợ lý Du lịch Đà Lạt 3 ngày 2 đêm)  
> **Môi trường:** Python 3.12 (`uv`), `agentscope==2.0.13`, `DeepSeekChatModel` (`deepseek-chat`)  
> **Mã nguồn thực hành:** [`code/chapter01/`](../../code/chapter01/)

---

## 1. Bài toán & Mục tiêu chương

Một mô hình ngôn ngữ lớn (**Large Language Model — LLM**) rất giỏi đọc hiểu và sinh văn bản, nhưng phần lớn bài toán thực tế không dừng lại ở "hỏi một câu, đáp một câu". Khi bạn nhờ trợ lý lên kế hoạch đi Đà Lạt 3 ngày 2 đêm, nó không thể tự biết sở thích nằm trong máy bạn, không nên tự bịa giá phòng và cũng không nên tự nhẩm cộng trừ chi phí dễ sai. Nó phải **đọc file dữ liệu cục bộ**, **tra cứu nơi lưu trú**, **gọi hàm tính dự toán**, xem kết quả thực tế trả về rồi mới quyết định bước tiếp theo: hỏi tìm lại nếu hết phòng phù hợp, so sánh hai phương án, hay chốt lịch trình.

Đó chính là khoảnh khắc một cuộc gọi LLM đơn lẻ trở thành **Agent (Tác tử AI)**.

Trong chương mở đầu này, chúng ta giải quyết trọn vẹn 3 mục tiêu:

1. **Nắm vững 6 trụ cột bản chất** từ [`how-agentic`](https://github.com/datawhalechina/how-agentic): quan hệ Agent–Environment, vòng lặp Perceive–Think–Act & Feedback, Context & Decision, thiết kế Travel Assistant, ranh giới Workflow vs Agent, và bước chuyển từ Agent Loop sang hệ thống Agent Harness.
2. **Mổ xẻ trực tiếp cơ chế bên trong `agentscope==2.0.13`:** Thay vì coi `Agent(...)` là hộp đen, bạn sẽ đối chiếu từng dòng vòng lặp tự viết với `Agent._reply_impl`, `Agent._next_action`, `ReActConfig`, `Toolkit`, `FunctionTool`, `PermissionDecision`, `AgentState` và luồng sự kiện `EventBase`.
3. **Chạy kiểm chứng thực tế với DeepSeek:** Xây dựng `travel_assistant` v1 cùng công cụ `trace_inspector.py`, đo và phân tích log thật giữa **Workflow cố định** và **Agent tự thích ứng** khi điều kiện bị thay đổi giữa chừng.

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Agent và Môi trường (Agent–Environment)

**Agent** là hệ thống có khả năng **cảm nhận môi trường**, **tự chủ chọn và thực thi hành động** theo mục tiêu đã cho, đồng thời **dùng phản hồi từ môi trường để tiếp tục ra quyết định** (Russell & Norvig, 2020).

**Môi trường (Environment)** là tập hợp các đối tượng bên ngoài mà Agent tương tác và trạng thái của chúng thay đổi theo thời gian. Với trợ lý dọn thư mục Downloads, môi trường là cây thư mục và tệp tin trên máy tính; mỗi lần di chuyển tệp, trạng thái môi trường đổi khác và hành động tiếp theo phải bám theo trạng thái mới. Với trợ lý du lịch của chương này, môi trường gồm các tài liệu sở thích/ràng buộc cục bộ (`preferences.md`, `constraints.md`), danh mục nơi lưu trú và bộ công cụ tính toán. Với robot (Chương 9), môi trường mở rộng ra thế giới vật lý qua cảm biến và cơ cấu chấp hành.

Điểm cần khắc cốt ghi tâm: **quyền tự chủ luôn nằm bên trong mục tiêu và ràng buộc do chương trình quy định**. Agent có thể tự quyết đọc file nào trước hay lọc phòng theo tiêu chí nào, nhưng không thể tự ý đọc file ngoài thư mục `data/`, không được bỏ qua trần ngân sách hay tự tuyên bố "đã đặt phòng xong".

### 2.2. Vòng lặp Perceive–Think–Act & Phản hồi (Agent Loop)

Quá trình Agent tiến dần tới mục tiêu qua nhiều lượt tương tác với môi trường được gọi là **Agent Loop** (còn gọi là **vòng lặp ReAct** — *Reasoning and Acting*, Yao et al., 2023). Trước khi vòng lặp bắt đầu, **Mục tiêu (Goal)** xác định đích cần đạt. Mỗi nhịp lặp xoay quanh ba chức năng và một mũi tên phản hồi:

- **Perceive (Cảm nhận):** Thu thập và tổ chức thông tin từ môi trường. Kết quả thu được gọi là **Observation (Quan sát)** — ví dụ nội dung `preferences.md` hoặc danh sách 0 phòng khớp ở Hồ Tuyền Lâm.
- **Think (Suy luận / Quyết định):** Kết hợp mục tiêu, quan sát hiện tại và lịch sử trước đó để chọn bước đi kế tiếp. Trong LLM Agent, mô hình đảm nhiệm phần này (khái niệm "Think" mô tả chức năng quyết định, không bắt buộc hệ thống phải hiển thị chuỗi suy nghĩ nội bộ).
- **Act (Hành động):** Biến quyết định thành thao tác thật thông qua **Tool (Công cụ)** — hàm Python do chương trình cung cấp. Mô hình chỉ *đề xuất* tên công cụ và tham số JSON; chương trình mới là bên thực sự chạy hàm.
- **Feedback (Phản hồi):** Kết quả thực thi (dữ liệu trả về, trạng thái thành công/lỗi) được ghi ngược lại vào ngữ cảnh để làm đầu vào cho lần gọi LLM kế tiếp. *Observation* nhấn mạnh thông tin nhận được là gì; *Feedback* nhấn mạnh thông tin đó điều chỉnh quyết định tiếp theo ra sao.

```mermaid
flowchart LR
    U["Mục tiêu & Yêu cầu người dùng"] --> CTX["Tổ chức Context hiện tại<br/>(system + lịch sử + tool schemas)"]
    subgraph Loop["Agent Loop (Perceive → Think → Act → Feedback)"]
        CTX --> LLM["Gọi LLM (Think)"]
        LLM --> CHK{"Có đề xuất<br/>tool_call?"}
        CHK -- "Có" --> EXEC["Kiểm tra tham số & quyền<br/>Thực thi Tool (Act)"]
        EXEC --> OBS["Ghi ToolResult vào lịch sử<br/>(Observation / Feedback)"]
        OBS --> CTX
    end
    CHK -- "Không" --> CONT{"Điều kiện dừng?<br/>(cur_iter / structured / middleware)"}
    CONT -- "Cần tiếp tục" --> CTX
    CONT -- "Dừng" --> OUT["Trả kết quả cuối<br/>(Chưa đồng nghĩa đã đúng!)"]
```

Vì vậy, **một lần gọi LLM kết thúc thường không có nghĩa nhiệm vụ đã hoàn tất.** Ở lượt 1, mô hình mới chỉ yêu cầu đọc file; phải đợi chương trình đọc xong và gọi lại mô hình ở lượt 2 thì mô hình mới có dữ liệu thật để tìm phòng. Và ngay cả khi vòng lặp dừng lại ở câu trả lời cuối, điều đó chỉ chứng minh *quá trình chạy đã kết thúc*, **chưa chứng minh câu trả lời đã thỏa mãn mọi ràng buộc thực tế** — vẫn cần bước kiểm chứng riêng (chúng ta sẽ thấy rõ ở Mục 5 và Chương 2–8).

### 2.3. Ngữ cảnh và Quyết định (Context & Decision)

Chất lượng quyết định của LLM phụ thuộc trực tiếp vào **Current Context (Ngữ cảnh hiện tại)** — toàn bộ thông tin gửi cho mô hình trong *một lần gọi cụ thể*: chỉ thị hệ thống (`system_prompt`), yêu cầu người dùng, đặc tả JSON Schema của các công cụ (`tools`), lịch sử tin nhắn và các kết quả tool đã trả về.

Kiến thức tiền huấn luyện giúp LLM hiểu khái niệm "Đà Lạt" hay "rừng thông", nhưng **không thể biết** nội dung file `constraints.md` nằm trên ổ cứng của bạn. Để thông tin bên ngoài tham gia được vào quyết định, hai việc riêng biệt phải cùng xảy ra:

1. **Thực thi công cụ** để lấy dữ liệu từ môi trường ngoài (ví dụ đọc file `preferences.md`).
2. **Đưa dữ liệu đó vào ngữ cảnh** của lần gọi LLM tiếp theo. Nếu chương trình chỉ trả chuỗi `"Đọc thành công"` mà không đính kèm nội dung tệp, mô hình vẫn hoàn toàn mù thông tin dù chương trình đã đọc xong!

Ngược lại, nếu cứ nối đuôi toàn bộ kết quả tool khổng lồ vào `messages` mãi mãi, cửa sổ ngữ cảnh sẽ phình to, tăng chi phí và làm loãng thông tin quan trọng. Việc chủ động thiết kế *cái gì được chọn, sắp xếp, nén hay đẩy ra ngoài* trong mỗi lần gọi chính là **Context Engineering (Kỹ thuật Ngữ cảnh)** — chủ đề trọng tâm của Chương 3.

### 2.4. Giải phẫu Function Calling trong bài toán Travel Assistant

Cơ chế nối giữa LLM và hàm Python là **Function Calling (Gọi hàm)**. Chương trình gửi danh sách đặc tả JSON Schema (tên hàm, mô tả công dụng, kiểu dữ liệu, ràng buộc `minimum`, `required`). Mô hình phản hồi bằng một hoặc nhiều yêu cầu gọi công cụ gồm: mã định danh (`id`), tên hàm (`name`) và chuỗi tham số JSON (`arguments`). Sau khi thực thi xong, chương trình phải gắn kết quả trả về đúng với mã `id` tương ứng để mô hình ghép cặp chính xác — đặc biệt khi mô hình gọi **song song nhiều tool trong cùng một lượt** (như gọi `read_travel_doc("preferences.md")` và `read_travel_doc("constraints.md")` cùng lúc).

Cần nhớ hai nguyên tắc thiết kế từ gốc:
- **Schema chỉ là hướng dẫn, không phải tường lửa:** Dù schema ghi `min_length=1` hay `ge=0`, chương trình vẫn bắt buộc kiểm tra lại tham số trước khi thực thi (chống path traversal, số âm, file không tồn tại).
- **Tài liệu và dữ liệu ngoài không phải chỉ thị mới:** Mọi nội dung đọc từ file hay web phải được coi là *dữ liệu tham khảo*, tránh bị chèn lệnh ẩn (prompt injection).

### 2.5. Workflow vs Agent: Đừng nhầm "có gọi LLM" với "Agentic"

| Tiêu chí | Workflow (Quy trình định sẵn) | Agent (Tác tử tự chủ) |
| --- | --- | --- |
| **Ai quyết định bước tiếp theo?** | Mã nguồn lập trình sẵn thứ tự, nhánh `if/else` | Mô hình LLM tự quyết định dựa trên quan sát & phản hồi mới |
| **Có thể gọi LLM không?** | Có — một hoặc nhiều bước bên trong quy trình | Có — ở mỗi nhịp suy luận trong vòng lặp |
| **Số lượt gọi công cụ** | Cố định hoặc bị giới hạn chặt bởi nhánh lập trình | Linh hoạt: có thể gọi lại công cụ với bộ lọc mới khi gặp 0 kết quả |
| **Điểm mạnh** | Dễ đoán, chi phí/độ trễ ổn định, dễ kiểm toán | Xử lý tốt tình huống biến động khó liệt kê trước |
| **Rủi ro chính** | Kẹt cứng khi dữ liệu thực tế lệch khỏi giả định ban đầu | Tốn thêm token/latency, có nguy cơ lặp sai hoặc lệch ràng buộc |

Tính chất **Agentic** không nằm ở việc có dùng thư viện AI hay không, mà nằm ở câu hỏi cốt lõi của cả bộ giáo trình: **Quyết định nào nên giao cho mô hình, quy tắc nào phải khóa cứng bằng chương trình?**

Quan trọng hơn nữa: cần **tách biệt *phạm vi quyết định* với *quyền thực thi***. Trong Travel Assistant, LLM được tự do chọn tham số tìm kiếm phòng và gọi hàm tính dự toán, nhưng không được phép đọc tệp ngoài `data/` hay tự sửa tệp hệ thống. Trong thực tế, hai mô hình thường kết hợp chặt với nhau: vòng lặp Agent gọi các Workflow xác định (như `estimate_budget`) để giữ độ chính xác số học tuyệt đối.

### 2.6. Từ Agent Loop đến Hệ thống Agent (Agent Harness)

Vòng lặp cốt lõi trong bản Python thuần của `how-agentic` chỉ dài khoảng 15 dòng, nhưng thứ giúp nó chạy an toàn trong thực tế lại là toàn bộ lớp bao quanh: chuẩn hóa đầu vào, xác thực quyền, thực thi song song/tuần tự, xử lý lỗi tool, theo dõi chi phí token, giới hạn số vòng lặp và lưu vết trạng thái. Toàn bộ phần bao quanh đó gọi là **Agent Harness (Hệ thống vận hành Agent)**, còn nơi tệp tin/dịch vụ/sandbox thực sự tồn tại gọi là **Execution Environment (Môi trường thực thi)**.

Ở 3 chương còn lại của Phần 1, chúng ta sẽ mở rộng đúng trục vòng lặp này:
- **Chương 2 (Công cụ & Thực thi):** Siết chặt Harness qua `ToolMiddlewareBase`, kết nối dịch vụ ngoài qua **MCP**, nạp hướng dẫn theo nhu cầu qua **Agent Skill (`SKILL.md`)**, nhóm công cụ (`ToolGroup`) và chốt chặn **HITL** (`PermissionEngine` + `AskUser`).
- **Chương 3 (Hiểu ngữ cảnh):** Kiểm soát kích thước token, offload kết quả lớn, nén lịch sử, đo và tối ưu **Prefix Cache / KV Cache**, định tuyến mô hình.
- **Chương 4 (Tri thức & Ký ức):** Truy hồi ngữ nghĩa bằng RAG cục bộ (`ZvecStore`) và giữ ký ức sở thích xuyên phiên.

---

## 3. Cầu nối sang Production: Tự viết từ đầu ↔ AgentScope 2.0.13

### 3.1. Bảng đối chiếu trực tiếp

Nếu bạn tự viết vòng lặp Python thuần như bản gốc `how-agentic`, mỗi cơ chế phải tự xây và bảo trì bằng tay. Dưới đây là ánh xạ 1-1 sang các lớp **có thật** trong `agentscope==2.0.13` (đã xác minh trực tiếp trong `.venv`):

| Cơ chế bản chất (`how-agentic`) | Bản tự viết Python thuần | Hiện thực trong `agentscope==2.0.13` |
| --- | --- | --- |
| Danh sách `messages` & trạng thái phiên | `list[dict]` tự nối đuôi | `AgentState` (`session_id`, `summary`, `context`, `reply_context`, `permission_context`, `tool_context`, `tasks_context`, `middle_context`) |
| Hàm `call_model` qua HTTP + retry | `urllib.request` / `openai` client tự xử lý stream & timeout | `DeepSeekChatModel` + `DeepSeekCredential` + `ModelConfig(max_retries=1, fallback_model=...)` |
| Bảng JSON Schema `TOOLS` | Viết tay dict JSON Schema | `Toolkit` + `FunctionTool` (tự sinh schema từ type hints `Annotated[T, Field(...)]` và docstring) |
| Kiểm tra quyền trước khi chạy tool | Các lệnh `if` rải rác trong `run_tool` | `PermissionDecision(behavior=PermissionBehavior.ALLOW / ASK / DENY)` + `PermissionEngine` |
| Hàm `run_tool` bắt lỗi & gắn `tool_call_id` | `try/except` + `json.dumps` thủ công | `Toolkit.call_tool(ToolCallBlock, AgentState)` → stream `ToolChunk` → gom thành `ToolResponse` (`ToolResultState.SUCCESS / ERROR / DENIED / INTERRUPTED`) |
| Vòng lặp `agent_loop(max_calls)` | `for _ in range(max_calls): ...` | `Agent._reply_impl()` + `Agent._next_action()` + `ReActConfig(max_iters=8, ...)` |
| Ghi log `print(...)` và `messages.json` | Chèn `print` cứng vào vòng lặp | Luồng sự kiện chuẩn hóa `Agent.reply_stream(...)` phát `EventBase` (`ReplyStartEvent`, `ModelCallStartEvent`, `ModelCallEndEvent`, `ToolCallStartEvent`, `ToolResultEndEvent`, `ReplyEndEvent`...) |
| Giao diện thử nghiệm nhanh | Tự viết vòng `input()` | `launch_console(agent)` (`agentscope.console`) |

### 3.2. Mổ xẻ bên dưới `Agent._reply_impl` & `Agent._next_action`

Để không biến `Agent` thành hộp đen, hãy xem trực tiếp cấu trúc máy trạng thái mà `agentscope==2.0.13` chạy bên trong `Agent._reply_impl`:

1. **Khởi tạo & tiếp nhận đầu vào:** Phân loại `inputs` (`Msg`, danh sách `Msg`, hoặc sự kiện HITL như `UserConfirmResultEvent`, `UserInterruptEvent`, `ExternalExecutionResultEvent`), phát `ReplyStartEvent`.
2. **Vòng lặp `while True` điều phối bởi `self._next_action(final_msg)`:** Hàm thuần đọc (read-only) trả về một trong ba hành động:
   - **`Reasoning(hint, tool_choice)`:** Nếu cần thì chèn `HintBlock`, chạy `self.compress_context()` (sẽ học kỹ ở Ch 3), tiêm trạng thái runtime rồi gọi `self._reasoning(...)` — phát chuỗi `ModelCallStartEvent`, các `*_DELTA`, và `ModelCallEndEvent` (chứa `input_tokens`, `output_tokens`, `cache_input_tokens`, `finished_reason`).
   - **`Acting(tool_calls)`:** Chia lô thực thi qua `self._batch_tool_calls(tool_calls)` (nhóm `sequential` hoặc `concurrent` dựa trên cờ `is_concurrency_safe` của từng tool!). Nếu có `RequireUserConfirmEvent` hoặc `RequireExternalExecutionEvent`, vòng lặp tạm dừng (parked) chờ người dùng phản hồi.
   - **`Exit(exit_msg, exit_events)`:** Phát `ReplyEndEvent` (trừ khi đang tạm dừng chờ HITL). Đặc biệt, `Agent._reply_impl` cho phép **Middleware chặn (`swallow`) `ReplyEndEvent`** để ép chạy thêm một vòng kiểm tra nữa, kèm chốt `made_progress` để ngăn vòng lặp vô tận nếu middleware nuốt sự kiện hai lần liền mà không có suy luận/hành động ở giữa.
3. **Cập nhật bộ đếm `cur_iter` thông minh:** `self.state.cur_iter += 1` chỉ tăng **khi mọi `tool_call` trong lượt đó đều đã có `tool_result` khớp**. Nhờ vậy, khi một lời gọi bị treo chờ xác nhận người dùng, số lượt không bị tính sai.
4. **Dừng mềm khi chạm `max_iters`:** Khi `self.state.cur_iter == self.react_config.max_iters`, thay vì cắt ngang thô bạo, `_next_action` chèn một `HintBlock` `<system-reminder>` yêu cầu mô hình tổng kết kết quả hiện có với `tool_choice=ToolChoice(mode="none")` (một lượt *ép tổng kết* cuối cùng). Sau lượt đó `self.state.cur_iter` tăng lên `max_iters + 1` (`> max_iters`), nên **kể cả khi lượt ép tổng kết thành công** và trả về `final_msg` thuần văn bản, nhánh `if final_msg is not None:` vẫn tính `exceeded_max_iters = self.state.cur_iter > self.react_config.max_iters` là `True`, gán `final_msg.finished_reason = ReplyFinishedReason.EXCEED_MAX_ITERS`, đồng thời **vẫn phát `ExceedMaxItersEvent` (deprecated) và `ReplyEndEvent(finished_reason=EXCEED_MAX_ITERS)` nhưng giữ nguyên nội dung tóm tắt trong `final_msg`**. Chỉ khi lượt ép tổng kết đó không tạo được `final_msg` thì framework mới trả thông báo dự phòng `"The maximum reasoning-acting iterations are exceeded."`.

Nhìn dưới dạng khung mã giả rút gọn từ chính `Agent._reply_impl()` trong `.venv`, khoảng cách với vòng lặp Python thuần 15 dòng ở `how-agentic` trở nên trong suốt hoàn toàn:

```python
# Khung rút gọn của Agent._reply_impl() trong agentscope==2.0.13
made_progress = True
while True:
    next_action = self._next_action(final_msg)
    match next_action:
        case Exit(exit_msg=exit_msg, exit_events=exit_events):
            if not exit_events:        # Đang tạm dừng chờ HITL
                yield exit_msg
                return
            for evt in exit_events:
                yield evt
            if self._receive_reply_end:
                yield exit_msg
                return
            # Middleware đã nuốt ReplyEndEvent để ép chạy thêm vòng mới
            assert made_progress
            made_progress = False
            final_msg = None
            continue
        case Reasoning(hint=hint, tool_choice=tool_choice):
            made_progress = True
            await self.compress_context()
            async for evt in self._reasoning(tool_choice=tool_choice):
                ...  # phát ModelCallStart/End & cập nhật final_msg
        case Acting(tool_calls=tool_calls):
            made_progress = True
            for batch in await self._batch_tool_calls(tool_calls):
                # sequential hoặc concurrent tùy ToolBase.is_concurrency_safe
                ...
    if not self.state.get_unfinished_tool_calls(self.name):
        self.state.cur_iter += 1
```

Điểm đáng học ở thiết kế production này là **mọi nhánh điều phối được tách sạch thành hàm thuần `_next_action()`**: dễ đọc, dễ kiểm thử, hỗ trợ tạm dừng chờ người dùng (`Exit(exit_events=None)`), hỗ trợ structured output grace iterations (`structured_output_grace_iters=5`) và hỗ trợ middleware can thiệp mà không phải sửa lõi vòng lặp.

### 3.3. Luồng sự kiện `EventBase` (Event-Driven Architecture)

Thay vì khóa chặt đầu ra vào chuỗi văn bản cuối cùng, `Agent.reply_stream(msg, yield_final_msg=True)` phát từng sự kiện có cấu trúc theo thời gian thực:

```mermaid
sequenceDiagram
    participant App as Chương trình / trace_inspector
    participant Ag as Agent (_reply_impl)
    participant LLM as DeepSeekChatModel
    participant TK as Toolkit (FunctionTool)

    App->>Ag: reply_stream(UserMsg, yield_final_msg=True)
    Ag-->>App: REPLY_START (session_id, reply_id)
    loop Khi cur_iter < max_iters và còn việc
        Ag-->>App: MODEL_CALL_START (model_name)
        Ag->>LLM: gửi messages + tool schemas
        LLM-->>Ag: TextBlock / ToolCallBlock deltas
        Ag-->>App: TEXT_BLOCK_* / TOOL_CALL_START / TOOL_CALL_END
        Ag-->>App: MODEL_CALL_END (in, out, cache_hit, reason)
        opt Có ToolCallBlock cần thực thi
            Ag-->>App: TOOL_RESULT_START (tool_call_id)
            Ag->>TK: call_tool(ToolCallBlock, AgentState)
            TK-->>Ag: ToolChunk → ToolResponse (success/error)
            Ag-->>App: TOOL_RESULT_END (tool_call_id, state)
        end
    end
    Ag-->>App: REPLY_END (finished_reason)
    Ag-->>App: Msg cuối cùng (do yield_final_msg=True)
```

### 3.4. Ba phát hiện quan trọng khi soi mã nguồn thực tế `agentscope==2.0.13`

1. **Một `Msg` trợ lý gom toàn bộ một lượt ReAct:** Bạn sẽ bất ngờ ở Mục 5 khi thấy `cur_iter=4` nhưng `len(agent.state.context)` chỉ là **`2`**! Nguyên nhân nằm trong `AgentState.append_context()`: mọi `TextBlock`, `ToolCallBlock` và `ToolResultBlock` phát sinh trong cùng một `reply_id` đều được **gộp nối tiếp vào cùng một `Msg` có `role="assistant"`**, giúp tách bạch gọn gàng từng lượt hội thoại người dùng–trợ lý.
2. **Mặc định an toàn `ASK` trên `FunctionTool` (khi `is_read_only=False`) và đường tắt chỉ đọc trong `PermissionEngine`:** Khi `is_read_only=False` (mặc định), `FunctionTool(..., permission=None)` trong `agentscope==2.0.13` trả `PermissionDecision(behavior=PermissionBehavior.ASK)` (*"Custom function tools must be explicitly allowed by the user."*) ở bước 4 (`tool.check_permissions()`). Ngược lại, khi `is_read_only=True`, bước 3 (read-only fast path) của `PermissionEngine` đã tự động `ALLOW` **trước** khi tới bước 4. Do đó trong Chương 1, `_READ_ONLY_ALLOW` đóng vai trò tài liệu phòng thủ tường minh cho 3 công cụ chỉ đọc; nếu muốn ép HITL `ASK` trên một tool `is_read_only=True`, bạn phải cấu hình `ask_rules` (bước 2).
3. **Chi tiết kiểu dữ liệu & bất đồng bộ thực tế:**
   - `Toolkit.add_tool`, `Toolkit.get_tool`, `Toolkit.get_tool_schemas` đều là hàm **`async`**.
   - `ToolCallBlock.input` là **chuỗi JSON (`str`)**, không phải `dict`.
   - `EventType.*.value` viết **in hoa** (`"REPLY_START"`), còn `ToolResultEndEvent.state` là `str` thường (`"success"`), và `ModelCallEndEvent.finished_reason` là enum `agentscope.model.FinishedReason` (`completed`, `length`, `content_filter`, `interrupted`).
   - `DeepSeekChatModel.__call__` là `async def` trả về `AsyncGenerator[ChatResponse]` trong đó các chunk trung gian có `is_last=False` và chunk cuối cùng `is_last=True` chứa toàn bộ nội dung tích lũy.

---

## 4. Thực hành từng bước với Code thật

### 4.1. Tổ chức thư mục `code/chapter01/`

```text
code/chapter01/
├── data/
│   ├── preferences.md          # Sở thích Đà Lạt: thiên nhiên, yên tĩnh, đi chậm, không tự lái xe máy
│   └── constraints.md          # Ràng buộc 3N2Đ, 1 người, trần 4.500.000 VND, rời trung tâm trước 16:00 ngày 3
├── travel_assistant/
│   ├── __init__.py
│   ├── tools.py                # build_travel_toolkit: read_travel_doc, search_stays, estimate_budget
│   └── main.py                 # create_travel_agent, run_trip_request, CLI (--console / --dump-trace)
├── trace_inspector.py          # Soi trực tiếp EventBase & AgentState sau lượt chạy
└── tests/
    ├── test_ch01_offline.py    # 19 test offline (0 token): schema, traversal, symlink, UTF-8, null byte, CLI, events
    └── test_ch01_live.py       # 2 kịch bản live DeepSeek: lập lịch trình & đối chiếu Workflow vs Agent
```

> **Quy ước `code/shared/`:** Không bao giờ tạo `code/__init__.py` để không che khuất module `code` chuẩn của Python. `shared/config.py` chỉ giúp đọc `.env` tạo `DeepSeekChatModel`, và `shared/trace_view.py` chỉ gom số liệu trace — `Agent`, `ReActConfig`, `ModelConfig`, `Toolkit`, `FunctionTool` đều xuất hiện nguyên bản ngay trong `travel_assistant/`.

### 4.2. Thiết kế 3 công cụ an toàn (`travel_assistant/tools.py`)

Thay vì trả về chuỗi thô khiến trạng thái luôn là `RUNNING`/`SUCCESS`, chúng ta trả về `ToolChunk` để báo rõ `ToolResultState.ERROR` khi gặp lỗi thật:

```python
def _json_chunk(payload: dict[str, Any], *, is_error: bool = False) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.ERROR if is_error else ToolResultState.SUCCESS,
        is_last=True,
    )
```

Ba công cụ mô phỏng thực tế của bài toán:
1. **`read_travel_doc(filename)`:** Chặn tên rỗng, đường dẫn tuyệt đối, có `drive`, thoát thư mục bằng `../` **và symlink escape** nhờ `.resolve()` trước `is_relative_to(base_dir)`. Khi file thiếu, trả JSON lỗi tiếng Việt rõ ràng với `ToolResultState.ERROR` để mô hình biết tự sửa thay vì sập tiến trình.
2. **`search_stays(area, max_price_per_night, quiet_only)`:** Tra 5 điểm lưu trú mô phỏng tại Đà Lạt. Chủ ý thiết kế: 2 homestay ở **Hồ Tuyền Lâm** đều yên tĩnh nhưng giá **980.000** và **1.150.000 VND/đêm**; 2 nơi yên tĩnh gần trung tâm (**Phường 4**, **Phù Đổng Thiên Vương**) giá **620.000** và **680.000 VND/đêm**; 1 khách sạn **Khu Hòa Bình** giá **520.000 VND/đêm** nhưng ồn (`quiet=False`). Cấu hình này tạo ra tình huống cực hay ở Kịch bản 2: lọc *Hồ Tuyền Lâm ≤ 700.000 VND* trả về **0 kết quả**!
3. **`estimate_budget(...)`:** Chuyển toàn bộ phép cộng nhân sang số học Python xác định (`stay_cost`, `food_cost`, `total_cost`, `within_budget`, `delta_vnd`), từ chối số âm.

Cả ba được gắn `is_read_only=True` và `permission=PermissionDecision(behavior=PermissionBehavior.ALLOW, ...)` khi đưa vào `Toolkit(tools=[...])`.

Thay vì phải viết tay dict `TOOLS` dài dòng như bản Python thuần, `FunctionTool` tự trích JSON Schema chuẩn gửi cho DeepSeek từ chính `Annotated[...]` và `Field(...)`:

```json
{
  "type": "function",
  "function": {
    "name": "search_stays",
    "description": "Tra cứu danh mục nơi lưu trú mô phỏng tại Đà Lạt theo khu vực, giá và độ yên tĩnh.",
    "parameters": {
      "properties": {
        "area": {
          "default": "",
          "description": "Từ khóa khu vực muốn tìm (ví dụ 'Hồ Tuyền Lâm', 'Phường 4'). Để trống để tìm toàn bộ.",
          "type": "string"
        },
        "max_price_per_night": {
          "default": 1500000,
          "description": "Giá tối đa mỗi đêm theo VND.",
          "minimum": 0,
          "type": "integer"
        },
        "quiet_only": {
          "default": false,
          "description": "Nếu true, chỉ trả về nơi lưu trú yên tĩnh.",
          "type": "boolean"
        }
      },
      "type": "object"
    }
  }
}
```

### 4.3. Soi trạng thái `AgentState` bằng `trace_inspector.py`

Sau khi `agent.reply_stream(...)` kết thúc, `trace_inspector.py` duyệt qua `agent.state.context` và in danh sách loại block trong từng `Msg`. Với một lượt chạy 4–5 vòng lặp ReAct, bạn sẽ thấy cấu trúc gọn gàng thay vì 10–12 dict rời rạc:

```text
state.context[0]  role="user"       name="user"             blocks=["text"]
state.context[1]  role="assistant"  name="TravelAssistant"  blocks=[
    "hint",                                       # HintBlock nội bộ đầu lượt
    "text", "tool_call", "tool_call",             # Lượt 1: đọc 2 tài liệu song song
    "tool_result", "tool_result",
    "text", "tool_call",                          # Lượt 2: search_stays
    "tool_result",
    "text", "tool_call", "tool_call",             # Lượt 3: so sánh 2 dự toán song song
    "tool_result", "tool_result",
    "text"                                        # Lượt 4: lịch trình cuối cùng
]
```

> Lưu ý: `hint` đứng đầu message trợ lý xuất hiện từ cơ chế tiêm trạng thái runtime của AgentScope 2.0.13 (sẽ phân tích kỹ `InjectionConfig` ở Chương 3).

### 4.4. Khởi tạo trực tiếp `Agent` (`travel_assistant/main.py`)

```python
def create_travel_agent(
    *,
    data_dir: Path | None = None,
    max_iters: int = 8,
    model: ChatModelBase | None = None,
    temperature: float | None = 0.0,
    max_tokens: int | None = 1500,
) -> Agent:
    resolved_dir = data_dir if data_dir is not None else DEFAULT_DATA_DIR
    resolved_model = (
        model
        if model is not None
        else create_deepseek_model(temperature=temperature, max_tokens=max_tokens)
    )
    toolkit = build_travel_toolkit(resolved_dir)
    return Agent(
        name="TravelAssistant",
        system_prompt=TRAVEL_SYSTEM_PROMPT,
        model=resolved_model,
        toolkit=toolkit,
        model_config=ModelConfig(max_retries=1),
        react_config=ReActConfig(max_iters=max_iters),
    )
```

Lưu ý tham số `model` tùy chọn chỉ nhằm cho phép truyền `_DummyChatModel` trong `test_ch01_offline.py` để kiểm thử cấu hình hoàn toàn không tốn token; khi chạy thật, nó mặc định tạo `DeepSeekChatModel` từ `.env`.

### 4.5. Lệnh chạy thực hành

Từ thư mục gốc repo (sau khi cấu hình `DEEPSEEK_API_KEY` trong `.env`):

```bash
# 1. Chạy 19 unit test offline (0 token, ~1 giây)
uv run pytest code/chapter01/tests/test_ch01_offline.py -v

# 2. Chạy toàn bộ offline + 2 kịch bản live DeepSeek kèm toàn bộ trace
uv run pytest code/chapter01/tests/ -v -s

# 3. Chạy Travel Assistant v1 và in bảng TraceSummary Markdown
uv run python -m chapter01.travel_assistant.main --dump-trace

# 4. Mở giao diện chat tương tác qua launch_console(agent)
uv run python -m chapter01.travel_assistant.main --console

# 5. Soi từng sự kiện EventBase & cấu trúc AgentState (ẩn *_DELTA để dễ đọc)
uv run python -m chapter01.trace_inspector
```

---

## 5. Phân tích Trace & Kết quả thực nghiệm

Toàn bộ số liệu dưới đây được ghi lại **nguyên bản** từ lần chạy thật `uv run pytest code/chapter01/tests/ -v -s` với model `deepseek-chat` (temperature `0.0`). Không có số liệu giả định.

### 5.1. Kịch bản 1: Lập lịch trình Đà Lạt 3 ngày 2 đêm (`4 lượt LLM`, `5 tool calls`)

Yêu cầu: đọc `preferences.md` và `constraints.md`, tìm nơi lưu trú phù hợp, gọi `estimate_budget` với trần 4.500.000 VND và lập lịch trình ngắn gọn.

Trích xuất log sự kiện từ `reply_stream` (ẩn các sự kiện `*_DELTA` để nhìn rõ bộ khung vòng lặp):

```text
cur_iter=4 | state.context len=2
  [REPLY_START] session=ab6a58ceaffa477dac92ca8fcd9ed91f reply=c8d6c8cdf2b947d3a8797736439c9b85 agent=TravelAssistant
  [HINT_BLOCK]
  [MODEL_CALL_START] reply=c8d6c8cdf2b947d3a8797736439c9b85 model=deepseek-chat
  [TOOL_CALL_START] id=call_00_KLVhX5zYGBqRs9iMN2Ke7883 tool=read_travel_doc
  [TOOL_CALL_START] id=call_01_4uRAKERJvqmVJyUJVCE09779 tool=read_travel_doc
  [MODEL_CALL_END] in=1433 out=88 cache_hit=0 reason=completed
  [TOOL_RESULT_END] id=call_00_KLVhX5zYGBqRs9iMN2Ke7883 state=success
  [TOOL_RESULT_END] id=call_01_4uRAKERJvqmVJyUJVCE09779 state=success
  [MODEL_CALL_START] model=deepseek-chat
  [TOOL_CALL_START] id=call_00_VGZ0rZRq5BMRUfmlPfB19884 tool=search_stays
  [MODEL_CALL_END] in=2164 out=87 cache_hit=1408 reason=completed
  [TOOL_RESULT_END] id=call_00_VGZ0rZRq5BMRUfmlPfB19884 state=success
  [MODEL_CALL_START] model=deepseek-chat
  [TOOL_CALL_START] id=call_00_EbmoE6dg7plRB6uuLlrO4072 tool=estimate_budget
  [TOOL_CALL_START] id=call_01_AvvlpcCFvY1LvgRYP3Hb5303 tool=estimate_budget
  [MODEL_CALL_END] in=2777 out=329 cache_hit=2176 reason=completed
  [TOOL_RESULT_END] id=call_00_EbmoE6dg7plRB6uuLlrO4072 state=success
  [TOOL_RESULT_END] id=call_01_AvvlpcCFvY1LvgRYP3Hb5303 state=success
  [MODEL_CALL_START] model=deepseek-chat
  [MODEL_CALL_END] in=3275 out=1259 cache_hit=3072 reason=completed
  [REPLY_END] reason=completed
```

Bảng chi tiết 4 lượt gọi LLM và 5 lời gọi công cụ:

| Lượt | Hành động Agent tự chọn | Input | Output | Cache hit | Tỷ lệ hit |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Gọi song song `read_travel_doc("preferences.md")` & `read_travel_doc("constraints.md")` | 1.433 | 88 | 0 | 0,0% |
| 2 | `search_stays(area="", max_price_per_night=1_500_000, quiet_only=True)` → trả 4 phòng | 2.164 | 87 | 1.408 | 65,1% |
| 3 | Gọi song song `estimate_budget` so sánh 2 phương án: Pine Hollow (**4.010.000**, dư 490.000) & Đồi Thông Nhỏ (**3.310.000**, dư 1.190.000) | 2.777 | 329 | 2.176 | 78,4% |
| 4 | Không còn tool call → sinh lịch trình cuối + nhắc dữ liệu mô phỏng & chưa đặt chỗ | 3.275 | 1.259 | 3.072 | 93,8% |
| **Tổng** | **4 lượt / 5 tool calls / 12.467,2 ms** | **9.649** | **1.763** | **6.656** | **69,0%** |

Ba điểm sáng đáng chú ý từ trace thật:
- **Gọi song song tự nhiên (Parallel Tool Calling):** AgentScope 2.0.13 thực thi cùng lúc 2 lệnh đọc file ở lượt 1 và 2 phép dự toán ở lượt 3 vì cả hai đều gắn `is_concurrency_safe=True` (mặc định của `FunctionTool`).
- **Tự chủ so sánh phương án:** Không hề bị ép trong prompt, DeepSeek vẫn tự gọi `estimate_budget` cho *hai* homestay ở hai mức giá/khoảng cách khác nhau (tự tăng tiền taxi từ 600k lên 700k cho Hồ Tuyền Lâm xa trung tâm hơn!) rồi chọn Pine Hollow làm phương án chính và Đồi Thông Nhỏ làm phương án dự phòng.
- **Sức mạnh của Prefix Cache ngay ở Chương 1:** Vì hệ thống giữ ổn định phần tiền tố (`system_prompt` + tool schemas + lịch sử đầu), tỷ lệ cache hit leo từ `0% → 65,1% → 78,4% → 93,8%`, giảm gần 70% token đầu vào phải tính lại! (Ta sẽ mổ xẻ sâu cơ chế KV/Prefix Cache ở Chương 3.)

### 5.2. Kịch bản 2: Đối chiếu Fixed Workflow vs Adaptive Agent khi đổi điều kiện giữa chừng

Tình huống: người dùng đổi ý giữa chừng — vẫn ưu tiên khu vực **Hồ Tuyền Lâm** yên tĩnh, nhưng giảm trần phòng còn **700.000 VND/đêm** và tổng ngân sách còn **3.200.000 VND**.

- **Kịch bản 2a (Fixed Workflow):** Chạy cứng đúng 3 lệnh (`read_travel_doc` x2 → `search_stays("Hồ Tuyền Lâm", 700_000, quiet_only=True)` trả về **`count: 0`**) rồi gọi LLM 1 lần duy nhất không có tool.
- **Kịch bản 2b (Adaptive Agent):** Giao cùng mục tiêu đó cho `TravelAssistant` có vòng lặp ReAct (`max_iters=8`).

| Chỉ số | 2a: Fixed Workflow | 2b: Adaptive Agent |
| --- | --- | --- |
| Số lượt gọi LLM (`turns`) | 1 | **5** (`cur_iter=5`, `state.context len=2`) |
| Tổng tool calls | 3 (cố định) | **6** (tự động điều chỉnh theo kết quả) |
| Chuỗi gọi `search_stays` | 1 lần → **`count=0`** (bế tắc) | Lần 1: Hồ Tuyền Lâm ≤700k → **`count=0`**; Lần 2: tự bỏ lọc `area` (giữ `quiet_only=True`, ≤700k) → **`count=2`** |
| Dự toán `estimate_budget` | Không có (không có dữ liệu phòng) | 2 lần song song với `budget_limit=3_200_000`: Đồi Thông Nhỏ (**2.860.000**, dư 340.000) & Mộc Garden (**2.740.000**, dư 460.000) |
| Input / Output tokens | 814 / 336 | 12.586 / 1.472 |
| Cache hit tokens | 0 (0,0%) | **10.624 (84,4%)** — *miss chỉ 1.962!* |
| Thời gian chạy | 2.017,4 ms | 5.993,1 ms |
| Khả năng hoàn thành mục tiêu | Chỉ báo *"chưa có phòng khớp, cần nới bộ lọc"* | **Tự nới bộ lọc, so sánh 2 phương án hợp lệ, tính lại dự toán và chốt lịch trình** |

Chi tiết từng lượt của Kịch bản 2b:
- Lượt 1 (`in=1537, out=85, cache_hit=1024`): đọc `preferences.md` & `constraints.md` (*cache ấm ngay từ lượt 1 nhờ tiền tố trùng với Kịch bản 1!*).
- Lượt 2 (`in=2265, out=109, cache_hit=1536`): `search_stays(area="Hồ Tuyền Lâm", max_price_per_night=700000, quiet_only=True)` → `count=0`.
- Lượt 3 (`in=2489, out=90, cache_hit=2304`): thấy `count=0`, **tự bỏ tham số `area`**, giữ `quiet_only=True` và `max_price_per_night=700000` → tìm ra Mộc Garden (620k) và Đồi Thông Nhỏ (680k).
- Lượt 4 (`in=2903, out=323, cache_hit=2560`): gọi song song `estimate_budget` cho cả 2 phòng với `budget_limit=3200000` → cả hai đều `within_budget=True`.
- Lượt 5 (`in=3392, out=865, cache_hit=3200`): đề xuất Đồi Thông Nhỏ House (vì gần đồi thông phía Bắc nhất), trình bày bảng dự toán 2.860.000đ và lịch trình 3 ngày kèm cảnh báo dữ liệu mô phỏng.

**Bài học về đánh đổi (Tradeoff):** Agent tự thích ứng *nhanh hơn người dùng phải hỏi lại nhiều vòng*, nhưng tiêu tốn gấp ~15× tổng input token (thực chất chỉ ~2,4× token *cache miss* nhờ Prefix Cache!) và gấp ~3× thời gian chạy so với Workflow 1 lượt. Vì vậy, với tác vụ cố định rõ ràng (ví dụ xuất báo cáo hóa đơn định kỳ), **hãy dùng Workflow**; chỉ mở vòng lặp **Agent** khi nhánh xử lý tiếp theo thực sự phụ thuộc vào quan sát thực tế khó đoán trước.

### 5.3. Đừng quên kiểm tra sau khi vòng lặp kết thúc

Trong cả hai trace, `REPLY_END` đều trả `reason=completed`, nhưng **bản thân sự kiện `completed` chưa đủ đảm bảo chất lượng**. Ta vẫn cần đối chiếu các ràng buộc cứng: ở Kịch bản 1, lịch trình có chọn đúng không tự lái xe máy không? Ngày 3 có rời trung tâm trước 16:00 (câu trả lời đề xuất 14:00 — có biên an toàn!) không? Các số tiền cộng lại có khớp tuyệt đối với đầu ra `estimate_budget` không? Ở Chương 2–8, các bước kiểm tra thủ công này sẽ dần được tự động hóa bằng middleware, schema cấu trúc và `OpenJudge`.

---

## 6. Góc nhìn Production & Bẫy thường gặp

### Checklist triển khai thực tế

- [ ] **Giới hạn cứng số vòng lặp & retry:** Luôn cấu hình `ReActConfig(max_iters=...)` và `ModelConfig(max_retries=...)` tường minh; không để mặc định `max_iters=50` cho tác vụ đơn giản kẻo lặp đốt tiền.
- [ ] **Đặc quyền tối thiểu (Least Privilege):** Chỉ gắn `PermissionBehavior.ALLOW` cho tool read-only/pure đã kiểm toán; mọi tool ghi file, gọi API có phí hoặc gửi email phải qua `ASK` hoặc `PermissionEngine` (Chương 2).
- [ ] **Chặn thoát thư mục (Path Traversal & Symlink):** Luôn kiểm tra đường dẫn rỗng, đường dẫn tuyệt đối/drive, gọi `.resolve()` rồi kiểm `is_relative_to(base_dir)` trước khi đọc file.
- [ ] **Số học xác định nằm ở Tool, không ở LLM:** Mọi phép tính tiền, tồn kho, ngày giờ quan trọng phải giao cho code Python.
- [ ] **Tách biệt dữ liệu và chỉ thị:** Khẳng định trong `system_prompt` rằng kết quả từ file/web chỉ là dữ liệu tham khảo (phòng ngừa prompt injection gián tiếp).
- [ ] **Đọc đúng trạng thái kết thúc & lỗi:** Luôn kiểm tra `ReplyEndEvent.finished_reason` (`completed` vs `length` vs `exceed_max_iters` vs `error`) và `ToolResultEndEvent.state` (`success` vs `error`), không giả định có text là đã thành công — ngược lại, với `exceed_max_iters`, **đừng vứt bỏ `final_msg`** nếu lượt ép tổng kết đã sinh bản tóm tắt hợp lệ; hãy gắn nhãn cảnh báo "đã chạm trần vòng lặp" thay vì xóa trắng kết quả.
- [ ] **Minh bạch nguồn dữ liệu:** Gắn cờ `simulated=True` / `disclaimer` ngay trong payload tool nếu dữ liệu chưa phải thời gian thực, tránh để Agent bịa độ chắc chắn giả.

### 5 bẫy thường gặp trên `agentscope==2.0.13`

1. **Quên `permission=` trên `FunctionTool` có `is_read_only=False` (mặc định):** Khi tool không đánh dấu chỉ đọc, `tool.check_permissions()` rơi về `PermissionBehavior.ASK`, khiến Agent dừng đột ngột chờ người dùng xác nhận trong kịch bản tự động không gắn UI. Ngược lại, khi `is_read_only=True`, bước 3 (read-only fast path) của `PermissionEngine` đã tự động `ALLOW` trước bước 4 — muốn ép hỏi người dùng trên tool chỉ đọc thì phải dùng `ask_rules`.
2. **Gọi `Toolkit.get_tool_schemas()` / `get_tool()` / `add_tool()` không có `await`:** Cả ba đều là coroutine `async` trong `2.0.13`; quên `await` sẽ nhận coroutine object và phát `RuntimeWarning`.
3. **Truyền `dict` vào `ToolCallBlock(input=...)`:** Pydantic v2 sẽ báo lỗi `ValidationError` vì `input` bắt buộc là chuỗi JSON (`str`).
4. **Cộng dồn mọi chunk khi gọi trực tiếp `DeepSeekChatModel`:** Stream trả các chunk tăng dần (`is_last=False`) rồi kết thúc bằng một chunk đầy đủ (`is_last=True`). Nếu nối hết chuỗi của mọi chunk sẽ bị **lặp đôi toàn bộ câu trả lời**! Chỉ lấy `if chunk.is_last:` (hoặc dùng `Agent.reply_stream` vốn đã tách sự kiện chuẩn).
5. **Nhầm `EventType.REPLY_START.value` là chữ thường:** Giá trị enum thật trong `2.0.13` là chữ in hoa (`"REPLY_START"`), còn `ToolResultEndEvent.state` lại là chuỗi chữ thường (`"success"`). Kiểm thử unit offline là cách rẻ nhất bắt sạch các lỗi hợp đồng kiểu này.

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tóm tắt 6 ý cốt lõi

1. **Agent** cảm nhận môi trường, tự chủ hành động theo mục tiêu và liên tục dùng phản hồi để hiệu chỉnh quyết định bên trong ranh giới chương trình đặt ra.
2. **Vòng lặp Perceive–Think–Act** cần cả hai bước riêng: *thực thi tool* và *đưa kết quả tool vào ngữ cảnh lượt sau*; kết thúc vòng lặp (`completed`) không tự động đồng nghĩa kết quả đã đúng.
3. **Workflow vs Agent** phân biệt bởi *ai quyết định bước tiếp theo*; hãy kết hợp cả hai — dùng vòng lặp Agent cho điều phối linh hoạt và dùng hàm/workflow xác định cho tính toán & ràng buộc cứng.
4. **AgentScope 2.0.13** hiện thực hóa vòng lặp này bằng máy trạng thái `Reasoning / Acting / Exit` trong `Agent._reply_impl`, với `ReActConfig` quản lý dừng mềm, `PermissionDecision` chốt quyền mặc định `ASK`, `Toolkit` quản lý gọi tool song song/tuần tự và `AgentState` gom trọn một lượt ReAct vào một `Msg` trợ lý.
5. **Luồng `EventBase`** (`reply_stream`) biến Agent từ hộp đen thành hệ thống quan sát được từng token, `cache_input_tokens`, tên tool và trạng thái kết thúc.
6. **Prefix Cache làm thay đổi bài toán kinh tế đa lượt:** Ở Kịch bản 2b, 84,4% input token trên 5 lượt được phục vụ từ cache, biến khả năng thích ứng nhiều bước trở nên thực tế trong production.

### Câu hỏi tư duy

1. **Quan sát vs Phản hồi:** Trong Kịch bản 2b (`search_stays` ở Hồ Tuyền Lâm trả về `count: 0`), kết quả đó đóng vai trò *Observation* như thế nào và đóng vai trò *Feedback* ra sao? Nếu `read_travel_doc` chỉ trả `{"ok": true}` mà không đính kèm `content`, điều gì sẽ xảy ra ở lượt gọi LLM thứ 2?
2. **Ranh giới tự chủ:** Ở Kịch bản 1, LLM tự gọi `estimate_budget` hai lần để so sánh hai khách sạn. Việc đó có vi phạm nguyên tắc an toàn không? Ngược lại, nếu cho phép LLM truyền trực tiếp đường dẫn hệ thống vào `open(path)` thì rủi ro nằm ở lớp nào?
3. **Đánh đổi Workflow vs Agent:** Khi nào việc thay thế Agent bằng Workflow 3 bước cố định lại **tốt hơn** dù kém linh hoạt hơn? Hãy dẫn chứng bằng số liệu token/độ trễ từ Mục 5.2.
4. **Cơ chế nội bộ AgentScope:** Tại sao trong trace Kịch bản 2b có `cur_iter=5` nhưng `len(agent.state.context)` chỉ bằng `2`? Điều này mang lại lợi ích gì khi quản lý lịch sử đa lượt (Chương 3)?
5. **Dừng mềm (`max_iters`):** Chuyện gì xảy ra trong `Agent._next_action()` ngay tại thời điểm `cur_iter == react_config.max_iters`? Vì sao thiết kế chèn `<system-reminder>` với `tool_choice="none"` tốt hơn việc ném ngay exception `ExceedMaxIters`?
6. **Kiểm chứng sau cùng:** Trong Kịch bản 1, dù `ReplyEndEvent.finished_reason == "completed"`, nêu 2 điều bạn vẫn phải tự kiểm tra bằng code hoặc người thật trước khi đưa lịch trình đó vào sản phẩm thương mại.

### Tài liệu tham khảo

- Datawhale — [`how-agentic` Chương 1 (bản gốc)](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part01/chapter01.md) & [`code/chapter01/README.md`](https://github.com/datawhalechina/how-agentic/blob/main/code/chapter01/README.md).
- Russell, S. & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
- Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR 2023.
- Anthropic (2024). [*Building effective agents*](https://www.anthropic.com/engineering/building-effective-agents).
- Anthropic (2025). [*Effective context engineering for AI agents*](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents).
- Model Context Protocol — [*Documentation*](https://modelcontextprotocol.io/docs/getting-started/intro) & Agent Skills — [*Specification*](https://agentskills.io/specification).
- AgentScope `v2.0.13` — mã nguồn gói đã cài trong `.venv`: `agentscope.agent.{Agent,ReActConfig,ModelConfig}`, `agentscope.tool.{Toolkit,FunctionTool,ToolChunk,ToolResponse}`, `agentscope.permission.PermissionDecision`, `agentscope.event`, `agentscope.state.AgentState`, `agentscope.console.launch_console`.
