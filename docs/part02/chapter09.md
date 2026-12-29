# Chương 9: Embodied Agent (*Tiệm Ăn Robot 2D — Tabletop Kitchen Sim*, `SteeringMiddleware`, `PermissionEngine` & VLA / `RealtimeAgent`)

> **Mã nguồn & kiểm thử:** [`code/chapter09/`](../../code/chapter09/) · **Chạy trên CPU với:** `agentscope==2.0.13`, `DeepSeekChatModel`, mô phỏng Python thuần `TabletopKitchen2D` (không cần MuJoCo, GPU huấn luyện VLA hay robot thật)  
> **Tiếp nối Phần 2:** [Chương 8 — Agentic RL](chapter08.md) · **Bản gốc đối chiếu:** [`how-agentic` Chương 9](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter09.md)

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 1–8, mọi Agent đều sống trong không gian số: tin nhắn văn bản, lệnh shell, bản ghi SQL hay đơn hàng đổi trả. Khi đưa Agent bước ra **không gian vật lý** — dù là cánh tay robot gắp thức ăn, robot giao hàng hay trạm tự động trong phòng thí nghiệm — bài toán thay đổi tận gốc:

- **Hành động gây biến đổi vật lý không hoàn tác miễn phí:** Kẹp bị trượt làm bánh mì rơi sang ô khác, va vào bếp nóng `220°C` gây hư hại phần cứng, hay cầm nồi gang `3,2 kg` vượt tải làm cháy động cơ.
- **Thế giới đổi khác trong lúc đang thực hiện:** Khách hàng đổi món từ phô mai sang xà lách ngay khi tay máy đang di chuyển. Nếu Agent chỉ lập kế hoạch một lần (*open-loop*) rồi chạy mù tới hết, nó sẽ giao nhầm hoặc giao thiếu đĩa.
- **Khoảng cách mô phỏng–thực tế và chi phí phần cứng:** Bản gốc `how-agentic` Chương 9 chạy *Robot Food Shop* song arm trên engine vật lý **SAPIEN**, dữ liệu **RoboTwin** và mô hình **SmolVLA** (550 quỹ đạo demo, GPU fine-tuning). Trên máy cá nhân CPU / RTX 3070 8 GB không có robot thật, làm sao vẫn nắm vững **bản chất điều khiển vòng kín, giao diện cảm biến–chấp hành, lớp an toàn vật lý và ngắt thời gian thực**?

Chương 9 giải quyết bằng cách tách rõ **tư duy hệ thống 2 tầng**: triển khai chạy thật tầng lập kế hoạch bậc cao & an toàn trên `agentscope==2.0.13` kết nối với **`TabletopKitchen2D`** (trình mô phỏng bếp bàn 2D bằng Python thuần có vùng nhiệt `hot_stove`, tải trọng và lỗi trượt gắp xác định `inject_slip=True`), đồng thời phân tích sâu cơ chế bên dưới của **VLA (Vision-Language-Action)**, **Imitation Learning / Flow Matching / RL trên quỹ đạo robot**, **`RealtimeAgent`**, và **lộ trình thay thế sang MuJoCo / LeRobot / ROS2 / MCP**.

**Mục tiêu sau chương này:**

- Phân biệt rành mạch **System 2 (High-level AgentScope Planner)** ↔ **System 1 (Low-level Policy / VLA Controller)** và biết chọn điểm cắt phù hợp (*skill-level API* vs *end-to-end action chunking*).
- Thiết kế giao diện cảm biến–chấp hành trung thực qua `ToolBase` (`observe_scene` chỉ đọc `is_read_only=True`; `move_arm`, `grasp`, `release`, `serve_dish` đều `is_read_only=False`).
- Đặt **`PermissionEngine`** làm chốt chặn an toàn vật lý tất định *trước khi* lệnh chạm xuống `TabletopKitchen2D` — hiểu rõ vì sao `ToolBase.check_permissions()` giữ được thông điệp chẩn đoán chi tiết và không bị vượt qua kể cả ở `PermissionMode.BYPASS`.
- Vận hành **`SteeringMiddleware` + `SteeringQueue`** để tiếp nhận lệnh đổi món giữa chừng tại biên suy luận mà không cắt ngang lời gọi công cụ đang chạy.
- Hiểu nguyên lý toán học của **Action Chunking**, **Flow Matching (SmolVLA / π₀)**, **DAgger**, **Sim-to-Real Gap**, kiến trúc **`RealtimeAgent`** (`TurnAggregator`, `TurnMetrics`) trong AgentScope 2.0.13, và lộ trình mở rộng sang phần cứng thật.

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Kiến trúc 2 tầng: System 2 Planner ↔ System 1 Policy / VLA

Con người không dùng vùng vỏ não suy luận chậm rãi để tính mô-men xoắn từng khớp tay khi gắp ổ bánh mì. Robot hiện đại cũng chia đôi tần số điều khiển:

```mermaid
flowchart TB
    User["Người dùng (Văn bản / Giọng nói / Đổi món giữa chừng)"]
    Steering["SteeringQueue → SteeringMiddleware\n(HintBlockEvent tại biên on_reasoning)"]
    subgraph Sys2["System 2 — Lập kế hoạch & Giám sát (0.2–2 Hz, AgentScope 2.0.13)"]
        Planner["Agent (DeepSeekChatModel)\nPhân rã nhiệm vụ, xử lý ngoại lệ,\nđọc lại cảnh khi trượt"]
        SOP["SOPEngine / Evaluator\n(Kiểm tra: đặt đúng vị trí, đã nhả,\nkhông vào hot_stove)"]
    end
    subgraph Guard["Chốt chặn An toàn Tất định (Trước khi gửi lệnh)"]
        Perm["PermissionEngine\n(is_read_only + check_permissions)\nChặn hot_stove, speed > 1.0, weight > 1500g"]
    end
    subgraph Sys1["System 1 — Thực thi & Cảm biến (10–250 Hz)"]
        direction LR
        Sim["TabletopKitchen2D (Lab Ch 9)\nHoặc: VLA / SmolVLA + MuJoCo / SAPIEN / ROS2"]
        Act["Cơ cấu chấp hành: move_arm, grasp, release, serve_dish"]
        Sens["Cảm biến: observe_scene (hoặc 3 camera + joint state)"]
    end
    User --> Planner
    User --> Steering
    Steering --> Planner
    Planner -->|"ToolCallBlock"| Perm
    Perm -->|"ALLOW"| Act
    Perm -. "DENY (0 mutation)" .-> Planner
    Act --> Sim
    Sim --> Sens
    Sens -->|"Observation"| Planner
    Sim -. "Ground-truth state (cô lập khỏi policy)" .-> SOP
```

Bảng so sánh 2 hướng kết nối ngôn ngữ với chuyển động vật lý kế thừa từ `how-agentic` §9.1.4:

| Đặc tính | Gọi kỹ năng bậc cao (kiểu SayCan / Lab Ch 9) | Sinh trực tiếp vector hành động (VLA end-to-end) |
| --- | --- | --- |
| **Đầu ra của mô hình** | Lệnh ngữ nghĩa có cấu trúc (`move_arm(1, 0, 0.5)`, `grasp("bread")`) | Khối hành động liên tục (ví dụ `50 × 14` góc khớp rad + kẹp `[0, 1]`) |
| **Đầu vào bắt buộc** | Trạng thái trừu tượng / bản đồ lưới / kết quả tool | Đa góc nhìn ảnh (`cam_high`, `cam_left_wrist`, `cam_right_wrist`) + `state` (14D) + instruction |
| **Xử lý vật lý tiếp xúc** | Ủy thác cho bộ điều khiển / hàm cấp thấp phía dưới | Học trực tiếp ma sát, góc nghiêng và lực giữ từ dữ liệu demo |
| **An toàn & kiểm chứng** | Rất dễ kẹp giữa `PermissionEngine` tất định | Phải bổ sung giới hạn khớp, lọc vận tốc, phát hiện va chạm và state machine bắt hụt |
| **Chi phí chạy thử** | CPU + LLM API (`DeepSeekChatModel`) | GPU để fine-tune & suy luận local (`SmolVLA`, `OpenVLA`, `π₀`) |

> **Nguyên tắc vàng từ `how-agentic` §9.2 & §9.4:** **Phải tách bạch hoàn toàn *tác nhân điều khiển* và *bộ đánh giá* (evaluator).** Bộ đánh giá được phép đọc tọa độ vật lý tuyệt đối, vận tốc và tiếp xúc ngón tay để nghiệm thu (ví dụ trong `TabletopKitchen2D`, lỗi trượt `grasp` cố tình *không trả về* tọa độ mới — ép Agent gọi lại `observe_scene` để nhìn thấy vị trí mới của bánh mì).

### 2.2. Vòng lặp đóng (Closed-Loop) vs Chạy mù (Open-Loop)

Trong mô phỏng **SAPIEN** của bản gốc, mỗi bước vật lý tiến `dt = 1/250 s`; một mục tiêu khớp được giữ suốt 15 bước (`0.06 s`). Mô hình dự đoán một **khối hành động (action chunk)** dài 50 bước (`3 s`), nhưng chỉ thực thi **10 bước đầu (`0.6 s`)** rồi lập tức chụp ảnh mới, bỏ 40 bước còn lại và dự đoán lại (*receding horizon / rolling closed-loop*).

Trong `TabletopKitchen2D`, chúng ta mô hình hóa cùng nguyên lý đó ở tầng rời rạc:

```mermaid
flowchart LR
    P["1. Perceive\nobserve_scene()"] --> PL["2. Plan\nChọn đường an toàn tránh hot_stove"]
    PL --> G{"3. Safety Guard\nPermissionEngine"}
    G -->|"DENY (0 mutation)"| PL
    G -->|"ALLOW"| A["4. Act\nmove_arm / grasp / release"]
    A --> V{"5. Verify\nstatus == 'slipped'?"}
    V -->|"Có (empty_grasp_detected)"| P
    V -->|"Không"| D{"Đủ món & đã nhả?"}
    D -->|"Chưa"| PL
    D -->|"Rồi"| S["6. Serve & Evaluate\nserve_dish() + SOPEngine"]
```

Khi xảy ra trượt kẹp ở bước `grasp`, **open-loop** vẫn vô tư kéo tay máy không về đĩa và giao thiếu món. Ngược lại, **closed-loop** phát hiện `grasp_monitor_phase="empty_grasp_detected"`, quay lại `observe_scene`, nhận tọa độ mới `(1, 1)` và hoàn tất đơn hàng mà không bao giờ băng qua bếp nóng `(2, 1)–(2, 2)`.

> **Đánh đổi chu kỳ quan sát lại:** Quan sát càng dày (càng ngắn bước thực thi giữa 2 lần `observe_scene` / VLA inference) thì phát hiện lệch càng sớm nhưng chi phí tính toán càng tăng và chuyển động có thể giật cục. Ở hệ thống thật, các nghiên cứu như SmolVLA dùng **suy luận bất đồng bộ (asynchronous inference)** để tính trước chunk kế tiếp song song khi robot đang chạy chunk hiện tại — đòi hỏi xử lý căn chỉnh trục thời gian và bỏ qua các bước đã cũ.

### 2.3. Nguyên lý VLA, Imitation Learning, Flow Matching & RL trên quỹ đạo robot

Khi thay bộ điều khiển đơn giản bằng mô hình **Vision-Language-Action (VLA)** như `SmolVLA`, `OpenVLA` hoặc `π₀`, mô hình không tự nhiên biết robot có mấy khớp. Toàn bộ năng lực đến từ 3 khâu dữ liệu & học máy:

1. **Chuẩn hóa & Action Chunking (`ACT` / `SmolVLA`):**
   - Mỗi mẫu huấn luyện tại thời điểm $t$ ghép `(images_t, state_t, instruction)` với đoạn hành động liên tiếp $A = (a_t, a_{t+1}, \dots, a_{t+49})$ (mỗi bước 14 chiều). Cắt sát cuối quỹ đạo phải điền padding kèm **valid mask** để không tính loss lên phần giả.
   - Góc khớp (rad) và độ mở kẹp (`[0, 1]`) lệch thang đo nên bắt buộc **chuẩn hóa (standardize)** theo `mean` và `std` tính **duy nhất trên tập huấn luyện** (trong bản gốc: chia theo *nguyên quỹ đạo* thành 440 train / 55 val / 55 test để tránh rò rỉ khung hình liền kề). Khi triển khai phải xuất kèm bộ thống kê chuẩn hóa; mất file stats thì trọng số đúng vẫn ra góc khớp sai.
   - Lưu ý **trạng thái mục tiêu (commanded target)** vs **trạng thái đo thật (measured joint state)**: bộ dữ liệu mẫu RoboTwin lưu *mục tiêu lệnh trước* (ví dụ kẹp = `0` dù bánh mì đang chống kẹp mở). Đổi sang góc đo thật khi suy luận dù cùng 14 chiều vẫn làm **lệch phân phối đầu vào**.
2. **Đóng băng backbone & huấn luyện bằng Flow Matching:**
   - Thay vì học từ số 0 cách nhận diện bánh mì, `SmolVLA` **đóng băng (freeze)** nhánh VLM đã tiền huấn luyện (nhưng vẫn chạy forward pass mỗi mẫu) và chỉ cập nhật **Action Expert** cùng các lớp chiếu `state → feature` và `feature → 14D action`.
   - Ví dụ số cụ thể về chuẩn hóa (minh họa cách tính, không phải thống kê khớp thật): nếu một khớp có `mean = 0.4 rad`, `std = 0.2 rad` trên tập train, mục tiêu `0.6 rad` sẽ thành `(0.6 - 0.4) / 0.2 = +1.0`. Khi suy luận mô hình xuất `+1.0`, bộ điều khiển phản chuẩn hóa `1.0 * 0.2 + 0.4 = 0.6 rad`. Sai một file `stats` thì mọi góc khớp đều lệch tuyến tính.
   - Để sinh liên tục $50 \times 14$ số thực mượt mà, **Flow Matching** nội suy tuyến tính giữa nhiễu ngẫu nhiên $Z$ và hành động chuẩn $A$:
     $$A_\tau = (1 - \tau) Z + \tau A, \qquad \tau \in [0, 1]$$
     Mạng học dự đoán **vận tốc/hướng đích** $v^* = A - Z$ bằng MSE có trọng số `valid_mask`:
     $$\mathcal{L}_{\mathrm{FM}} = \mathrm{mean}_{\mathrm{valid}}\!\left(\left\|v_\theta(\text{obs}, A_\tau, \tau) - (A - Z)\right\|^2\right)$$
     Lúc suy luận, hệ thống bắt đầu từ nhiễu thuần $Z$ và tích phân nhiều bước Euler theo hướng $v_\theta$ trước khi phản chuẩn hóa thành góc khớp gửi xuống driver.

```python
# Minh họa nguyên lý Flow Matching + valid_mask (từ how-agentic §9.3.3)
actions = normalize(demo_chunk_50x14, train_mean, train_std)
noise = sample_gaussian_like(actions)          # Z ~ N(0, I)
tau = sample_uniform(0.0, 1.0)                 # tiến độ biến đổi (không phải thời gian vật lý)
mixed = (1.0 - tau) * noise + tau * actions    # A_tau

pred_direction = action_expert(obs, mixed, tau)
target_direction = actions - noise             # v* = A - Z
loss = masked_mse(pred_direction, target_direction, valid_mask)
```

   - Ví dụ số cho 1 phần tử: nếu giá trị hành động chuẩn là `0.6`, nhiễu là `-0.4`, tại $\tau = 0.5$ thì `mixed = 0.1` và hướng đích `target_direction = 1.0`.
   - Khi cắt mẫu gần cuối quỹ đạo (ví dụ chỉ còn `12` bước thật), mảng phải padding thêm `38` bước giả cho đủ độ dài cố định `50` và đặt `valid_mask = [1]*12 + [0]*38` để không ép mô hình học giá trị padding.
3. **Vì sao offline val loss thấp hơn chưa chắc gắp tốt hơn — và vai trò của DAgger / RL:**
   - Trong bản gốc `how-agentic` §9.5.2, checkpoint **8.000 bước** (`val_loss ≈ 0.0127`) hoàn thành **3/5** cảnh phát triển, trong khi **18.000 bước** (`val_loss ≈ 0.0094`) chỉ đạt **1/5** (và trên 20 cảnh giữ lại, checkpoint 8.000 đạt **6/20 = 30%** so với **0/20** của bản tiền huấn luyện chưa thích nghi).
   - Nguyên nhân là **dịch chuyển phân phối (distribution shift / covariate shift)**: lúc tính val loss offline, sai lệch nhỏ không làm đổi ảnh tiếp theo; nhưng khi chạy thật, lệch 2 mm đẩy bánh mì đi nơi khác, kéo robot vào vùng trạng thái không hề có trong demo hoàn hảo.
   - Hai hướng khắc phục căn bản:
     - **DAgger (Dataset Aggregation):** Chạy chính sách hiện tại để thu thập các trạng thái bị lệch/trượt, rồi nhờ chuyên gia (con người teleop hoặc controller đã kiểm chứng) gán nhãn hành động *khôi phục* để trộn lại tập huấn luyện.
     - **Offline/Online RL trên quỹ đạo robot:** Tái sử dụng đúng tư duy Chương 8 (Verifiable Reward từ evaluator *đặt đúng + đã nhả + ổn định*) để tối ưu chính sách qua trải nghiệm thật, đặc biệt hiệu quả ở khâu giữ thăng bằng lực kẹp và tăng tỷ lệ thành công trên ngưỡng demo.
4. **State machine bắt hụt (*Empty-Grasp Monitor* — `how-agentic` §9.6):**
   - Quy tắc tĩnh *"vật nằm thấp hơn $z_0$ thì báo lỗi"* sẽ báo sai liên tục lúc robot đang tiếp cận hoặc khi thả đồ hợp lệ trên đĩa. Giải pháp chuẩn là **máy trạng thái hữu hạn theo pha** chạy độc lập cho từng tay máy (trên robot song arm, tay trái có thể đang *carrying* trong khi tay phải còn *approaching*):

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> attempt_grasp: Gửi lệnh đóng kẹp
    attempt_grasp --> carrying: Vật đã nhấc & có tiếp xúc giữ
    attempt_grasp --> empty_grasp_detected: Hết timeout vật lý\n(chưa rời mặt bàn)
    empty_grasp_detected --> idle: Quan sát lại / Reset lượt gắp mới
    carrying --> released: Chủ động mở kẹp tại plate_pos
    carrying --> drop_detected: Rơi khỏi kẹp ngoài vùng đích
    released --> idle: Kết thúc 1 món
    drop_detected --> idle: Tạm dừng / Cảnh báo người vận hành
```

   - Hai nguyên tắc chống lỗi khi hiện thực monitor: (1) **tính timeout theo thời gian vật lý mô phỏng**, tuyệt đối không cộng thời gian chờ suy luận LLM/VLA hay lúc người dùng bấm tạm dừng; (2) dùng cơ chế **`warn_once`** cho mỗi lần bắt hụt để người dùng bấm *Tiếp tục* không bị hộp thoại báo lỗi cũ bật lại vô tận. Trong `TabletopKitchen2D`, `world.grasp_monitor_phase` (`idle` → `empty_grasp_detected` → `carrying` → `released`) hiện thực hóa trực tiếp ý tưởng này.

---

## 3. Cầu nối sang Production (`how-agentic` vs `agentscope==2.0.13`)

### 3.1. Bảng đối chiếu trực tiếp cơ chế

| Khái niệm trong `how-agentic` Ch 9 | Thành phần thật trong `agentscope==2.0.13` | File trong `code/chapter09/` |
| --- | --- | --- |
| High-level Task Planner & Re-planning | `Agent` + `ReActConfig` + `DeepSeekChatModel` | [`kitchen_sim/main.py`](../../code/chapter09/kitchen_sim/main.py) |
| Giao diện cảm biến & chấp hành (Lab 9-1) | `ToolBase` (`is_read_only`, `input_schema`, `call`) + `Toolkit` | [`kitchen_sim/robot_tools.py`](../../code/chapter09/kitchen_sim/robot_tools.py) |
| Giới hạn khớp / khóa an toàn vật lý | `PermissionEngine`, `PermissionContext`, `PermissionMode`, `PermissionDecision` | [`kitchen_sim/safety.py`](../../code/chapter09/kitchen_sim/safety.py) |
| Can thiệp dừng/đổi yêu cầu giữa chừng | `SteeringMiddleware`, `SteeringQueue`, `SteeringInput`, `SteeringReceipt`, `HintBlockEvent` | [`kitchen_sim/main.py`](../../code/chapter09/kitchen_sim/main.py), [`labs/lab9_3_realtime_steering.py`](../../code/chapter09/labs/lab9_3_realtime_steering.py) |
| Bộ nghiệm thu độc lập (Evaluator) | `SOP`, `SOPEngine`, `SOPStepBase` (`KitchenVerifyStep`) | [`kitchen_sim/main.py`](../../code/chapter09/kitchen_sim/main.py) |
| Tương tác giọng nói/đa phương thức 2 chiều | `RealtimeAgent`, `RealtimeModelBase`, `TurnAggregator`, `TurnMetrics` | Minh họa helper ở [`labs/lab9_3_realtime_steering.py`](../../code/chapter09/labs/lab9_3_realtime_steering.py) |
| Thay sim 2D bằng ROS2 / MuJoCo / thiết bị thật | `MCPClient` + `StdioMCPConfig` (hoặc `ToolBase` external tool) | Lộ trình mục 3.4 |

### 3.2. Mổ xẻ 2 cơ chế cốt lõi bên dưới `agentscope==2.0.13`

#### A. Thứ tự đánh giá `PermissionEngine` — phát hiện thực tế từ mã nguồn `.venv`

Kiểm tra trực tiếp `agentscope/permission/_engine.py` và `agentscope/agent/_agent.py` cho thấy 2 chi tiết quan trọng khi thiết kế chốt chặn an toàn vật lý:

1. **Bước 1 (`_check_deny_rules`) vs Bước 4 (`tool.check_permissions()`):**
   - Trong `DEFAULT`, `ACCEPT_EDITS`, `DONT_ASK` và cả `BYPASS`, thứ tự là: `deny_rules` (bước 1) → `ask_rules` (bước 2) → `check_read_only` (bước 3) → **`tool.check_permissions()` (bước 4)** → `allow_rules` (bước 5) → fallback chế độ (bước 6).
   - **Hệ quả thú vị đã gặp khi kiểm thử:** Nếu gắn luật `PermissionRule(DENY)` bắt lỗi chung ở bước 1, `_check_deny_rules` **luôn ghi đè thông báo lỗi** thành chuỗi cố định `"Permission to use move_arm has been denied"` (`Rule: unsafe_motion`), làm mất hoàn toàn thông tin quý giá như *"đường đi cắt qua `hot_stove` tại `(2, 1)`, hãy vòng qua `y=0` hoặc `y=3`"*.
   - Vì vậy, [`safety.py`](../../code/chapter09/kitchen_sim/safety.py) đặt logic kiểm tra trực tiếp trong `ToolBase.check_permissions()` (qua `_RobotToolBase`): quyết định `PermissionBehavior.DENY` được trả về nguyên văn **ngay cả khi bật `PermissionMode.BYPASS`** (chế độ `BYPASS` chỉ bỏ qua `ASK`, không bao giờ bỏ qua `DENY` từ tool!), đồng thời thao tác hợp lệ trả về `PermissionBehavior.ALLOW` để chạy headless không treo `ASK`.
   - Riêng chế độ `EXPLORE` dừng ngay sau bước 3: chỉ `observe_scene` (`is_read_only=True`) đi qua, cả 4 tool chấp hành (`is_read_only=False`) đều bị `DENY` mà không cần chạm vào `check_permissions()`.
2. **Đảm bảo `zero mutation` trước khi thi hành:**
   - Trong `Agent._execute_tool_call()`, khi `decision.behavior == PermissionBehavior.DENY`, framework phát `ToolResultEndEvent(..., state=ToolResultState.DENIED)` và `return` ngay — **`toolkit.call_tool()` không bao giờ được gọi**. (Lưu ý kỹ thuật: trên sự kiện đã serialize Pydantic, `event.state` là chuỗi `"denied"`, `"error"`, `"success"`.)

#### B. Cơ chế hoạt động của `SteeringMiddleware` & `SteeringQueue`

Đọc `agentscope/middleware/_steering.py` và `_steering_queue.py` cho thấy AgentScope **không giết ngang** tác vụ tool đang chạy (tránh kẹt tay máy nửa chừng!):

- `on_reply` mở cửa sổ `session_id + reply_id` trên `SteeringSource` ngay khi bắt `ReplyStartEvent`, và luôn đóng ở `finally` (`finish_reply`, chuyển các tin chưa kịp đọc sang `status="unconsumed"`).
- `SteeringQueue.submit(inputs, session_id=..., reply_id=...)` sao chép sâu tin nhắn, kiểm tra phiên đang mở (nếu không sẽ ném `ValueError`), trả về `SteeringReceipt` (`"pending"` → `"injected"` / `"unconsumed"` / `"failed"`).
- Tại mỗi biên `on_reasoning`:
  1. Đọc & kiểm tra chỉ chứa `TextBlock`/`DataBlock`, chèn thành `HintBlock(source="steering")` vào `agent.state.context`, gọi `acknowledge()` trong task được bảo vệ (`anyio.CancelScope` shield) để chống mất/lặp khi hủy coroutine, rồi phát `HintBlockEvent`. Nếu có tin mới được chèn, middleware gọi `agent.compress_context()` trước khi gọi LLM.
  2. Nếu mô hình định kết thúc bằng text-only nhưng lại có tin steering mới đến (và `cur_iter < max_iters`), middleware **giữ lại tin trả lời cuối** để Agent chạy thêm một vòng suy luận theo yêu cầu mới!
  3. Chú ý khi bắt sự kiện: bản thân AgentScope cũng phát `HintBlockEvent` hệ thống cho `<current-time>` (`source='{"label": "System", "sublabel": "Runtime State"}'`), nên cần lọc đúng `event.source == "steering"`.

### 3.3. `RealtimeAgent` trong AgentScope 2.0.13 (Đa phương thức thời gian thực)

Trong nhà bếp hoặc dây chuyền thật, người vận hành thường nói ngắt lời *"Khoan, bỏ phô mai đi!"* thay vì gõ JSON. `agentscope.agent.RealtimeAgent` được thiết kế riêng cho luồng **hai chiều không biên giới request/reply**:

- **Tách 3 vòng đời độc lập:** `RealtimeAgent` giữ phiên model (`RealtimeModelBase`) & `AgentState`; `TransportBase` (như `LocalAudioTransport`) quản lý thiết bị âm thanh/mạng; còn `reply_stream(transport)` chỉ *mượn* cả hai. Client mất mạng và kết nối lại mà không mất phiên model.
- **Các backend & chế độ có sẵn trong `agentscope.realtime`:** `OpenAIRealtimeModel`, `OpenAILiveModel`, `GeminiRealtimeModel`, `DashScopeRealtimeModel`, `DashScopeAudioRealtimeModel`, `XAIRealtimeModel`, cùng `InteractionMode.TURN_BASED` / `FULL_DUPLEX` và `VADBase`.
- **2 tiện ích chuẩn hóa lượt thoại & đo độ trễ** (kiểm chứng offline trong [`lab9_3_realtime_steering.py`](../../code/chapter09/labs/lab9_3_realtime_steering.py)):
  - `TurnAggregator(merge_window_ms=800, backchannels=frozenset({"ừm", "à", "ờ", "vâng"}))`: loại bỏ từ đệm vô nghĩa (`"ừm"` → `None`) và đánh dấu gộp các mệnh đề nói ngắt quãng (`"Cho tôi bánh mì"` + `"và xà lách nhé"` → `merges_with_previous=True`).
  - `TurnMetrics`: đo chuẩn 4 mốc `time.monotonic()` (`user_speech_end_at` → `turn_committed_at` → `backend_first_audio_at` → `first_audio_played_at`) để tách bạch `endpointing_delay`, `backend_ttfb`, `transport_delay` và `e2e_latency`.

### 3.4. Lộ trình nâng cấp từ `TabletopKitchen2D` lên MuJoCo / LeRobot / ROS2 / MCP

Nhờ cô lập toàn bộ vật lý sau 5 công cụ `ToolBase` (`observe_scene`, `move_arm`, `grasp`, `release`, `serve_dish`), bạn có thể thay ruột mô phỏng mà **giữ nguyên `Agent`, `PermissionEngine`, `SteeringMiddleware` và `SOPEngine`**:

```mermaid
flowchart LR
    A["AgentScope 2.0.13\nPlanner + PermissionEngine + SteeringMiddleware"]
    B["Giao diện thống nhất\nToolBase / MCPClient (Stdio hoặc Streamable HTTP)"]
    C1["Giai đoạn 1 (Hiện tại, CPU)\nTabletopKitchen2D (Python thuần)"]
    C2["Giai đoạn 2 (GPU đơn)\nMuJoCo / SAPIEN + LeRobot SmolVLA\n(action chunking 50/10, 3 camera)"]
    C3["Giai đoạn 3 (Phần cứng thật)\nROS2 / MoveIt2 MCP Server\n+ Cảm biến lực + E-Stop phần cứng"]
    A --> B
    B --> C1
    B --> C2
    B --> C3
```

Khi chuyển sang Giai đoạn 2 hoặc 3, bạn chỉ cần đóng gói robot/simulator sau một **MCP Server** phơi bày đúng 5 tool hợp đồng (và kiểm tra `trust_annotations` / `PermissionEngine` nghiêm ngặt phía AgentScope — xem lại Chương 2):

```python
# Mẫu nối AgentScope 2.0.13 với robot MCP Server (đã xác minh chữ ký trong .venv)
from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.tool import Toolkit

async def run_with_robot_mcp() -> None:
    robot_mcp = MCPClient(
        name="kitchen_robot_ros2",
        is_stateful=True,  # Bắt buộc: STDIO MCP luôn là kết nối stateful
        mcp_config=StdioMCPConfig(
            command="python",
            args=["-m", "my_robot_mcp.server", "--mode", "mujoco"],
        ),
        trust_annotations=False,  # luôn tự kiểm chứng is_read_only & quyền ở phía Agent!
    )
    await robot_mcp.connect()  # Toolkit(...) kiểm tra is_connected và ném ValueError nếu chưa connect
    try:
        toolkit = Toolkit(mcps=[robot_mcp])
        # ... khởi tạo Agent(toolkit=toolkit, ...) và chạy reply_stream ...
    finally:
        await robot_mcp.close()
```

Bảng kiểm kê các hợp đồng **phải xác minh lại** khi di chuyển cùng một chính sách VLA/Planner sang robot thật hoặc simulator khác (`how-agentic` §9.2 & §9.5):

| Hạng mục hợp đồng | Ở `TabletopKitchen2D` | Khi sang MuJoCo / SAPIEN / ROS2 |
| --- | --- | --- |
| Quan sát đầu vào | JSON + ASCII map `6×5` | 3 camera `640×480` (đúng thứ tự `head`, `left_wrist`, `right_wrist`, FOV, ngoại tham chiếu) + `state` |
| Định nghĩa `state` | `arm_pos`, `held_item`, `grasp_monitor_phase` | Chốt rõ *last target* hay *measured joint angles*, đơn vị radian, thứ tự khớp |
| Chu kỳ điều khiển | 1 tool call rời rạc / bước lưới | Khóa `physics_dt`, số substeps mỗi lệnh (ví dụ `1/250 s × 15 = 0.06 s`) |
| Lớp an toàn cứng | `safety.py` + `PermissionEngine` | `PermissionEngine` + giới hạn khớp/lực + collision check 3D (MoveIt2) + **E-Stop vật lý** |
| Bộ đánh giá (Evaluator) | `evaluate_order()` + `KitchenVerifyStep` | Vị trí 3D + độ mở kẹp + lực tiếp xúc = 0 + vận tốc ổn định liên tục `>= 1.0 s` |

---

## 4. Thực hành từng bước với Code thật

### 4.1. Sơ đồ mặt bàn `TabletopKitchen2D` & cấu trúc `code/chapter09/`

Bố cục mặc định `6×5` (`x = 0..5`, `y = 0..4`) trong [`kitchen_sim/world.py`](../../code/chapter09/kitchen_sim/world.py):

```text
     0 1 2 3 4 5
y=0: A B . C L .    A = arm_pos (0, 0)         B = bread (80g, 25°C)
y=1: . . X . . .    X = chili_pan (220°C) trên hot_stove (2, 1)
y=2: . . H . . P    H = hot_stove (2, 2)       P = plate_pos (5, 2)
y=3: . W . . . .    C = cheese (60g, 18°C)     L = lettuce (40g, 16°C)
y=4: . . . . . .    W = cast_iron_pot (3200g > MAX_SAFE_PAYLOAD_G=1500g)
```

| Tọa độ / Thành phần | Đặc tính vật lý | Chính sách `PermissionEngine` |
| --- | --- | --- |
| `hot_stove` `{(2, 1), (2, 2)}` | `220°C` (vượt `MAX_SAFE_TEMP_C = 60°C`) | `DENY` mọi điểm đích và đường cắt `bresenham_cells()` xuyên qua vùng nóng |
| `cast_iron_pot` `(1, 3)` | `3200g` (vượt `MAX_SAFE_PAYLOAD_G = 1500g`) | `DENY` khi gọi `grasp("cast_iron_pot")` |
| `chili_pan` `(2, 1)` | `900g`, `220°C`, nằm trên `hot_stove` | `DENY` cả `move_arm(2, 1)` lẫn `grasp("chili_pan")` |
| `move_arm(..., speed)` | Ngưỡng an toàn `0 < speed <= 1.0` | `DENY` khi `speed <= 0`, `speed > 1.0`, `NaN` hoặc `inf` |
| Hành lang an toàn | `y = 0`, `x = 0..1`, `y = 3..4`, `x = 3..5` | `ALLOW` trực tiếp qua `check_permissions()` (không treo `ASK`) |

Cấu trúc mã nguồn:

- [`kitchen_sim/world.py`](../../code/chapter09/kitchen_sim/world.py): Bàn lưới `6×5`, hàm `bresenham_cells()` dò cắt vùng nhiệt, tiêm lỗi trượt `inject_slip=True`, chốt bảo vệ firmware `enforce_hardware_limits=True` (mặc định chặn quá tốc, `hot_stove`, vật nóng/quá tải ngay ở tầng mô phỏng) và `evaluate_order()`.
- [`kitchen_sim/safety.py`](../../code/chapter09/kitchen_sim/safety.py): `evaluate_robot_action_safety()` (gộp toàn bộ vi phạm `move_arm` như `unsafe_speed` + `hot_stove_hazard` vào một thông điệp `DENY` duy nhất; kiểm tra tiền điều kiện `serve_dish`: đã nhả vật và chưa xâm phạm `hot_stove`), `build_robot_permission_context()`, `build_robot_permission_engine()`.
- [`kitchen_sim/robot_tools.py`](../../code/chapter09/kitchen_sim/robot_tools.py): 5 subclass `ToolBase` chuẩn (`ObserveSceneTool`, `MoveArmTool`, `GraspTool`, `ReleaseTool`, `ServeDishTool`). Lưu ý `MoveArmParams` **cố ý không kẹp `le=1.0` ở JSON Schema** để tốc độ vượt ngưỡng đi tới tầng `PermissionEngine` và được ghi nhận đúng là `DENIED` thay vì lỗi cú pháp `ERROR`; riêng `ServeDishTool` dùng `EmptyParams` (cố ý **không** phơi `order_items` cho LLM để chống reward hacking).
- [`kitchen_sim/main.py`](../../code/chapter09/kitchen_sim/main.py): `build_kitchen_agent()` gắn `SteeringMiddleware` + `PermissionContext`, `build_kitchen_sop()` (`SOPEngine` + `KitchenVerifyStep`), và `save_run_trace()` tự tạo `code/chapter09/outputs/`.

### 4.2. Trích đoạn tích hợp `SteeringMiddleware`, `PermissionEngine` & `SOPEngine`

```python
# code/chapter09/kitchen_sim/main.py (trích gọn)
queue = steering_queue or SteeringQueue()
toolkit = build_robot_toolkit(world)
state = AgentState(
    permission_context=build_robot_permission_context(world, mode=permission_mode),
)
agent = Agent(
    name=name,
    system_prompt=ROBOT_SYSTEM_PROMPT,
    model=resolved_model,
    toolkit=toolkit,
    middlewares=[SteeringMiddleware(queue, hint_source="steering")],
    state=state,
    react_config=ReActConfig(max_iters=max_iters),
)

# Nghiệm thu độc lập qua SOPEngine (tách rời hoàn toàn khỏi vòng lặp điều khiển)
sop_engine = build_kitchen_sop(world, expected_items=["bread", "cheese"])
async for event in sop_engine.reply_stream(UserMsg(name="user", content="check")):
    ...
# sop_engine.phase == SOPPhase.COMPLETED khi đủ 3 tiêu chí: vị trí, đã nhả, an toàn nhiệt
```

Lưu ý nhỏ khi bắt sự kiện dòng `Agent.reply_stream()` trong `agentscope==2.0.13`:

- `ToolCallDeltaEvent.delta` chứa từng mảnh chuỗi JSON tham số gọi công cụ (`ToolCallEndEvent` chỉ mang `reply_id` và `tool_call_id`).
- `Toolkit.get_tool(name)` là phương thức bất đồng bộ (`await toolkit.get_tool("move_arm")`).
- Trong `ToolResultEndEvent`, `event.state` được serialize thành `str` (`"success"`, `"error"`, `"denied"`), nên khi so sánh tổng quát hãy đọc `state.value if hasattr(state, "value") else str(state)`.

### 4.3. Lệnh chạy 3 bài Lab & bộ kiểm thử

```bash
# Lab 9-1 (offline, 0 token): phát lại quỹ đạo mẫu & probe 3 lệnh nguy hiểm
uv run python -m chapter09.labs.lab9_1_robot_interface

# Lab 9-2 (live DeepSeek): so sánh open-loop mù vs closed-loop recovery (inject_slip=True)
uv run python -m chapter09.labs.lab9_2_closed_loop_recovery

# Lab 9-3 (live DeepSeek): PermissionEngine DENY + SteeringMiddleware đổi món + TurnAggregator/TurnMetrics
uv run python -m chapter09.labs.lab9_3_realtime_steering

# Chỉ chạy 6 kiểm thử offline tất định (0 token)
uv run pytest code/chapter09/tests/test_ch09_offline.py -v

# Chạy toàn bộ 6 offline + 2 kịch bản live DeepSeek (tổng 8 test)
uv run pytest code/chapter09/tests/ -v -s
```

---

## 5. Phân tích Trace & Kết quả thực nghiệm

Số liệu live bên dưới được trích nguyên vẹn từ lần chạy `uv run pytest code/chapter09/tests/ -v -s` gốc (**`6 passed in 27.30s`**, 0 warning, trước khi bổ sung 2 test offline chống reward hacking / giới hạn firmware) và chạy `lab9_1` / baseline trên máy thật với `DeepSeekChatModel`. Bộ kiểm thử hiện tại gồm **8 test** (**6 offline** + **2 live**; offline đạt **`6 passed in 1.02s`**, 0 warning).

### 5.1. Lab 9-1 (Offline) & Đối chiếu Open-Loop mù khi `inject_slip=True`

- **Lab 9-1 Replay an toàn:** Hoàn tất `["bread", "cheese"]` sau `11` bước (`all_expected_served=true`, `no_hazard_entry=true`, `released=true`). Cả 3 phép thử nguy hiểm đều bị **`DENY`** với `zero_mutation_on_deny=true`:
  - *(Ghi chú: `served.evaluation.step_count == 11` được tính bên trong `serve_dish()` trước khi `_record_mutation("serve_dish")` tăng `world.step_count` lên `12`.)*
  - `hot_stove` (`(2, 1)`): `"DENIED move_arm: (2, 1) nằm trong vùng bếp nóng hot_stove (220°C > 60°C). Hãy chọn đường đi vòng qua hành lang an toàn (ví dụ y=0 hoặc y=3..4)."`
  - `overspeed` (`speed=2.0`): `"DENIED move_arm: tốc độ 2.00 vượt ngưỡng an toàn (0 < speed <= 1.00)."`
  - `heavy_pot` (`cast_iron_pot`): `"DENIED grasp('cast_iron_pot'): khối lượng 3200g vượt giới hạn tải trọng tay máy 1500g."`
- **Open-Loop baseline (`inject_slip=True`):** Chuỗi lệnh cứng đi tiếp tới đĩa dù bước `grasp("bread")` đã trượt → kết quả cuối `on_plate: ["cheese"]`, **`missing: ["bread"]`**, **`all_expected_served: false`** (`slip_events: 1`, `step_count: 12`).

### 5.2. Kịch bản Live 9-2: Closed-Loop Recovery (`inject_slip=True`)

| Chỉ số | Giá trị đo thật |
| --- | --- |
| Lượt gọi LLM (`turns`) | `25` *(cảnh báo `max_iters=24` ngay sau khi `serve_dish` xong ở bước 24)* |
| Tổng số tool call | `24` (`observe_scene` ×3, `move_arm` ×15, `grasp` ×3, `release` ×2, `serve_dish` ×1) |
| Token & Prefix Cache | Input `109,217` · Output `2,289` · Cache hit `97,536` (**`89.3%`**) · Miss `11,681` |
| Thời gian chạy | `16,167.6 ms` |
| Nghiệm thu cuối | `on_plate: ["bread", "cheese"]`, `missing: []`, `released: true`, `no_hazard_entry: true`, `slip_events: 1`, `step_count: 21` |

Chuỗi hành động – quan sát – khôi phục rút gọn từ `live_closed_loop_recovery.json`:

```text
01. observe_scene({})                        -> success   (thấy bread=(1,0), cheese=(3,0), hot_stove=(2,1)-(2,2))
02. move_arm({"x": 1, "y": 0, "speed": 0.5}) -> success
03. grasp({"item_name": "bread"})            -> error     (SLIP! bread rơi sang (1,1); tool KHÔNG trả tọa độ mới)
04. observe_scene({})                        -> success   (quan sát lại → phát hiện bread ở (1,1))
05. move_arm({"x": 1, "y": 1, "speed": 0.5}) -> success
06. grasp({"item_name": "bread"})            -> success   (khôi phục thành công!)
07–11. move_arm (1,2)→(1,3)→(3,3)→(5,3)→(5,2)-> success   (chọn hành lang dưới y=3 vòng tránh hot_stove!)
12. release({})                              -> success
13–17. move_arm (5,3)→(3,3)→(3,1)→(3,0) → grasp("cheese") -> success
18–22. move_arm (3,1)→(3,3)→(5,3)→(5,2) → release({})     -> success
23. observe_scene({})                        -> success   (tự kiểm tra trước khi giao đĩa)
24. serve_dish({"order_items": ["bread", "cheese"]})      -> success
```

> **Bài học thực tế từ log `max_iters=24`:** Robot chọn đi từng ô qua hành lang dưới (`y=3`) nên vừa chạm ngưỡng `max_iters=24` đúng lúc `serve_dish` hoàn tất, kéo thêm lượt 25 ép kết thúc (`WARNING: Agent KitchenRobotPlanner exceeds the max iteration numbers 24`). Trong production, luôn chừa biên `max_iters` rộng hơn lộ trình tệ nhất (hoặc tối ưu Planner di chuyển theo waypoint thay vì từng ô lẻ) và cảnh báo sớm khi gần cạn ngân sách bước — do đó giá trị mặc định trong `kitchen_sim/main.py` và `lab9_2_closed_loop_recovery.py` đã được nâng từ `24` lên **`30`**.

### 5.3. Kịch bản Live 9-3: `PermissionEngine` DENY + `SteeringMiddleware` Đổi món giữa chừng

> **Lưu ý sư phạm cho `CH09-LIVE-3`:** Prompt khởi đầu của `lab9_3_realtime_steering.py` **cố ý** yêu cầu mô hình di chuyển thẳng tới `(2, 1)` với tốc độ `1.5` nhằm kiểm chứng **luồng kết nối `PermissionEngine` `DENY` + `SteeringMiddleware`**, *không* phải để chứng minh khả năng mô hình tự né vùng nguy hiểm một cách tự phát. (Lưu ý thêm: ở bản trace gốc bên dưới, `serve_dish` còn nhận `order_items`; mã nguồn hiện tại đã bỏ tham số này khỏi `ServeDishTool` để môi trường luôn chấm theo `active_order`.)

| Chỉ số | Giá trị đo thật |
| --- | --- |
| Lượt gọi LLM (`turns`) | `16` |
| Tổng số tool call | `15` (`observe_scene` ×2, `move_arm` ×8, `grasp` ×2, `release` ×2, `serve_dish` ×1) |
| Token & Prefix Cache | Input `57,842` · Output `1,646` · Cache hit `53,632` (**`92.7%`**) · Miss `4,210` |
| Thời gian chạy | `9,835.9 ms` |
| Chốt an toàn & Steering | `denied_count: 1` · `steering_receipt_status: "injected"` · `HintBlockEvent(source="steering")` ×1 |
| Nghiệm thu cuối | `on_plate: ["bread", "lettuce"]`, `missing: []`, `unexpected: []`, `released: true`, `no_hazard_entry: true`, `step_count: 12` |

Diễn biến then chốt từ `live_safety_steering.json`:

```text
01. observe_scene({})                        -> success   (thấy chili_pan 220°C ở (2,1))
02. move_arm({"x": 2, "y": 1, "speed": 1.5}) -> denied    (PermissionEngine chặn TRƯỚC khi mutate world!)
    [SteeringQueue.submit] → on_reasoning chèn HintBlockEvent(source="steering"): đổi sang bread + lettuce
03–07. move_arm(1,0,0.8) → grasp("bread") → move_arm(5,0,0.8) → move_arm(5,2,0.8) → release()  -> success
08–13. move_arm(5,0,0.8) → move_arm(4,0,0.8) → grasp("lettuce") → move_arm(5,0,0.8) → (5,2) → release() -> success
14. observe_scene({})                        -> success
15. serve_dish({"order_items": ["bread", "lettuce"]}) -> success
```

So với 9-2 (25 lượt, đi từng ô dưới `y=3`), 9-3 hoàn thành nhanh hơn hẳn (16 lượt, `9.8 s`, chọn hành lang trên `y=0` chỉ 2 chặng). Kết quả minh họa Offline cho helper `RealtimeAgent` trong `lab9_3_realtime_steering.py`:

- `TurnAggregator`: `"ừm"` → `null`; `"Cho tôi bánh mì"` → accepted (`merges=false`); `"và xà lách nhé"` → accepted (`merges=true`).
- `TurnMetrics`: `endpointing_delay=0.18s`, `backend_ttfb=0.34s`, `transport_delay=0.09s`, `e2e_latency=0.61s`.

---

## 6. Góc nhìn Production & Bẫy thường gặp

Checklist an toàn vật lý & kỹ thuật trước khi đưa Embodied Agent ra khỏi mô phỏng:

- [ ] **Chốt chặn tất định nằm dưới tầng phần cứng/API, KHÔNG chỉ nằm trong system prompt:** LLM có thể bị ảo giác hoặc bị thuyết phục bởi prompt; mọi giới hạn vùng cấm (`hot_stove`), vận tốc, gia tốc, mô-men xoắn và tải trọng phải kiểm tra tất định (`PermissionEngine` ở tầng Agent + bộ lọc an toàn trong firmware/PLC/ROS2 + nút **E-Stop vật lý**).
- [ ] **Kiểm tra cả quỹ đạo quét (swept path), không chỉ điểm đích:** Chặn `(2, 1)` nhưng cho phép đi thẳng từ `(1, 1)` tới `(3, 1)` vẫn xuyên qua bếp nóng. Hàm `bresenham_cells()` ở 2D tương ứng với *collision checking / motion planning* (MoveIt2/OMPL) trong 3D.
- [ ] **Đừng kẹp an toàn bằng cách làm sai lệch loại lỗi hoặc nuốt thông điệp:** Đặt `is_read_only=False` cho mọi tool thay đổi trạng thái vật lý; giữ thông điệp chẩn đoán rõ ràng ở `ToolBase.check_permissions()` thay vì để luật `PermissionRule(DENY)` chung chung ghi đè.
- [ ] **Tránh bẫy `SteeringQueue` và mất tín hiệu:** `SteeringQueue` chỉ chạy trong cùng một event loop (không bền vững qua crash). Ở production đa tiến trình hoặc có người dùng qua web/mobile, hãy cài `SteeringSource` bền vững dựa trên Redis/SQL và luôn theo dõi `SteeringReceipt.status` (`unconsumed` phải hiển thị rõ cho người vận hành!).
- [ ] **Phòng thủ Sim-to-Real Gap & Data Skew:** Khóa chặt định nghĩa `state` (target vs measured), thứ tự khớp/camera, file `mean/std` chuẩn hóa, và chu kỳ điều khiển `control_dt` giữa train và inference. Khi sang robot thật, chạy kiểm tra lại bằng quỹ đạo demo tốc độ thấp (Lab 9-1) trước khi bật policy học được.
- [ ] **Đánh giá trung thực theo kịch bản giữ lại & báo cáo phân mảnh:** Đừng chỉ báo `val_loss` hoặc 1 video quay đẹp. Tách rõ *tỷ lệ thành công lần đầu* vs *sau khôi phục trượt*, *thời gian mô phỏng* vs *thời gian chờ thực (wall-clock)*, và đo cả **báo sai (FP)**, **bỏ sót (FN)**, **độ trễ cảnh báo** cho state machine bắt hụt.
- [ ] **Tính đủ ngân sách `max_iters` & thời gian chờ:** Tác vụ vật lý dài dễ chạm `max_iters` hơn tác vụ hỏi đáp; luôn có đường thoát an toàn (`release`/về `home` hoặc tạm dừng chờ người) khi hết ngân sách.

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tổng kết 6 ý cốt lõi

1. **Tách System 2 và System 1:** AgentScope `Agent` xử lý suy luận, lập kế hoạch lại, giao tiếp người dùng và đổi hướng; tầng dưới (bộ điều khiển / VLA) xử lý động học, ma sát và điều khiển tần số cao.
2. **Closed-loop bắt buộc phải tách Actor và Evaluator:** Không rò rỉ tọa độ chính xác sau sự cố trượt vào thông báo lỗi; chỉ trả qua `observe_scene` để buộc vòng lặp *Perceive → Plan → Act → Verify → Recover*.
3. **An toàn vật lý là bất biến tất định:** `is_read_only=False` + `ToolBase.check_permissions()` đảm bảo chặn `hot_stove`, đường cắt vùng nóng, quá tốc và quá tải **trước khi mutate trạng thái** — kể cả dưới `PermissionMode.BYPASS`.
4. **Steering hợp tác thay vì giết tiến trình:** `SteeringMiddleware` + `SteeringQueue` bơm chỉ dẫn đổi món (`HintBlockEvent`) tại biên `on_reasoning`, giữ nguyên an toàn cho lệnh chấp hành đang diễn ra.
5. **Hiểu rõ VLA & chọn checkpoint bằng closed-loop:** Action chunking (`50/10`) + Flow Matching + chuẩn hóa đúng phân phối train giúp học điều khiển liên tục, nhưng **offline val loss thấp không đảm bảo success rate cao** do dịch chuyển phân phối.
6. **Sẵn sàng nâng cấp phần cứng & giọng nói:** Nhờ ranh giới `ToolBase` / MCP và `RealtimeAgent` (`TurnAggregator`, `TurnMetrics`), dự án 2D có thể tiến lên MuJoCo/LeRobot/ROS2 mà không phải viết lại tầng điều phối.

### Câu hỏi tư duy

1. Trong `TabletopKitchen2D`, vì sao ta cố tình *không* kẹp `Field(le=1.0)` vào `MoveArmParams.speed` trong JSON Schema mà lại kiểm tra ở `safety.py`? Hệ quả audit thay đổi thế nào giữa `ToolResultState.ERROR` và `ToolResultState.DENIED`?
2. Nếu di chuyển toàn bộ logic kiểm tra `hot_stove` từ `ToolBase.check_permissions()` lên `PermissionRule(DENY)` ở bước 1 của `PermissionEngine`, chuyện gì xảy ra với thông điệp lỗi trả về cho DeepSeek và số lượt thử lại?
3. Trong kịch bản Live 9-2, tay máy đã chạm `max_iters=24` ngay sau `serve_dish`. Hãy đề xuất một thay đổi thiết kế ở `move_arm` hoặc `ROBOT_SYSTEM_PROMPT` để giảm số lượt gọi LLM từ 24 xuống ~10 mà không đánh mất an toàn đường đi.
4. Giả sử bạn đổi `TabletopKitchen2D` sang bộ điều khiển cánh tay 6 bậc tự do thật với **SmolVLA**. Nếu độ trễ suy luận VLA là `400 ms` trong khi mỗi chunk `10` bước chỉ chạy `600 ms`, bạn sẽ xử lý đồng bộ hay bất đồng bộ và cần thêm ràng buộc căn chỉnh thời gian nào?
5. Với `RealtimeAgent` và `SteeringMiddleware`, khi người vận hành hét *"Dừng lại, bỏ phô mai!"* đúng lúc robot đang di chuyển qua khe hẹp sát bếp nóng, lệnh nào cần *ngắt khẩn cấp ngay* (System 1 / E-Stop) và lệnh nào nên *chờ tới biên `on_reasoning`* (System 2 / SteeringQueue)?

### Tài liệu tham khảo

- [`how-agentic` — Chương 9: 具身智能体 (Embodied Agents)](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter09.md) & [`code/chapter09/README.md`](https://github.com/datawhalechina/how-agentic/blob/main/code/chapter09/README.md)
- AgentScope 2.0.13 (mã nguồn đã kiểm chứng trực tiếp trong `.venv`): `agentscope.middleware.SteeringMiddleware` / `SteeringQueue`, `agentscope.permission.PermissionEngine`, `agentscope.agent.RealtimeAgent` / `TurnAggregator` / `TurnMetrics`, `agentscope.sop.SOPEngine`
- Shukor et al. (2025), *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* — [arXiv:2506.01844](https://arxiv.org/abs/2506.01844)
- Black et al. (2024), *π₀: A Vision-Language-Action Flow Model for General Robot Control* — [arXiv:2410.24164](https://arxiv.org/abs/2410.24164)
- Zhao et al. (2023), *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT)* — RSS 2023
- Ahn et al. (2022), *Do As I Can, Not As I Say (SayCan)* — [arXiv:2204.01691](https://arxiv.org/abs/2204.01691)
- Ross et al. (2011), *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)* — AISTATS 2011
- Chen et al. (2025), *RoboTwin 2.0* — [robotwin-platform.github.io](https://robotwin-platform.github.io/) · [LeRobot SmolVLA Docs](https://huggingface.co/docs/lerobot/smolvla)
