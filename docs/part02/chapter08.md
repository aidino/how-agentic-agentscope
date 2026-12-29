# Chương 8: Agentic RL (*Calculator* & *E-commerce Returns*, GRPO vs GiGPO, `OpenJudge`, `Trinity-RFT` & `TuFT`)

> **Mã nguồn & kiểm thử:** [`code/chapter08/`](../../code/chapter08/) · **Chạy trên CPU với:** `agentscope==2.0.13`, `py-openjudge==0.2.5`, `pyyaml`, `DeepSeekChatModel` (không cài PyTorch/vLLM/Ray trên máy 8 GB VRAM; kèm cấu hình YAML & workflow mẫu đã đối chiếu schema chính thức `Trinity-RFT==0.6.0` và `TuFT==0.2.2`)  
> **Tiếp nối Phần 2:** [Chương 7 — Agent Tự tiến hóa](chapter07.md) · **Bản gốc đối chiếu:** [`how-agentic` Chương 8](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter08.md)

---

## 1. Bài toán & Mục tiêu chương

Ở Chương 7, chúng ta đã giúp *Thị trấn Đèn Lồng* **tự tiến hóa ngoài tham số** — giữ nguyên trọng số mô hình nền, biến phản hồi lỗi thành thẻ ký ức `ReMe`, tệp `SKILL.md` nạp nóng và hàm kiểm tra Python tất định. Cách làm đó rẻ, nhanh và dễ kiểm soát, nhưng có một giới hạn cứng: **mô hình nền vẫn không tự thay đổi phân phối xác suất chọn hành động**. Nếu một mô hình nhỏ thường xuyên quên bước hỏi xác nhận, gọi thừa công cụ hoặc bỏ qua sự kiện khách đổi ý dù đã đọc hướng dẫn, bạn cần bước sang **Agentic Reinforcement Learning (Agentic RL)**.

Tuy nhiên, đưa RL vào Agent đa lượt khó hơn nhiều so với huấn luyện chatbot một lượt:

- **Tín hiệu thưởng thưa và trễ (Delayed Sparse Rewards):** Kết quả chỉ rõ ràng sau 5–10 lượt gọi tool và đối thoại. Nếu chỉ chấm đúng/sai ở cuối phiên, làm sao biết *bước nào* giúp thành công và *bước nào* dư thừa?
- **Biên giới môi trường & dữ liệu:** Đáp án kiểm tra và ý định ẩn của khách hàng không được lọt vào prompt. Một hành động `issue_refund` chưa được xác nhận — hoặc đã bị khách rút lại khi đổi ý — phải bị môi trường chặn đứng.
- **Chi phí hạ tầng GPU:** Chạy trực tiếp full GRPO/GiGPO với vLLM + FSDP2/Ray đòi hỏi cụm GPU nhiều card, vượt xa RTX 3070 8 GB VRAM trên máy cá nhân.

Vì vậy, Chương 8 áp dụng cách tiếp cận thực dụng: **chạy thật toàn bộ vòng lặp môi trường, rollout, chấm thưởng và tính toán advantage ngay trên CPU với DeepSeek**, đồng thời **chuẩn bị sẵn cấu hình YAML và Workflow đúng hợp đồng `Trinity-RFT==0.6.0` & `TuFT==0.2.2`** để khi có GPU cluster là triển khai ngay.

**Mục tiêu sau chương này:**

- Xây dựng 2 môi trường xác định có verifiable reward trên CPU: **`CalculatorEnv`** (nhiều bước tính toán qua AST an toàn) và **`ReturnsEnv`** (đổi trả thương mại điện tử `R104` có `draft versioning`, idempotency và kịch bản **khách đổi ý giữa chừng** từ hoàn tiền sang đổi size).
- Nắm chắc công thức toán học và cơ chế bên dưới của **GRPO** (cấp quỹ đạo) và **GiGPO** (cấp quỹ đạo + nhóm bước theo *anchor state*), kiểm chứng trực tiếp trên rollout thật từ DeepSeek.
- Tích hợp an toàn **`py-openjudge==0.2.5`** làm bộ chấm rubric kết hợp với Verifiable DB Reward — và hiểu qua bằng chứng thật vì sao **Judge thiếu ngữ cảnh trace** sẽ chấm sai nghiêm trọng.
- Đọc hiểu kiến trúc tách lớp **Explorer – Buffer – Trainer** của **`Trinity-RFT==0.6.0`** và cấu hình multi-tenant on-policy RL của **`TuFT==0.2.2`**, kèm checklist các bẫy thực tế (*reward hacking*, *group collapse*, *off-policy staleness*).

---

## 2. Nguyên lý bản chất (First Principles)

### 2.1. Từ một lượt sinh văn bản đến tối ưu hóa chính sách đa lượt

Tại bước tương tác thứ $t$, mô hình không chỉ nhìn câu hỏi ban đầu mà nhìn toàn bộ lịch sử quan sát $h_t$ (đề bài, hành động đã chọn, kết quả công cụ trả về và lời khách hàng đã nói). Chính sách $\pi_\theta$ lấy mẫu hành động kế tiếp:

$$a_t \sim \pi_\theta(\cdot \mid h_t)$$

Tập hợp toàn bộ các bước tạo thành một quỹ đạo (trajectory) $\tau$. Sau khi hoàn tất, bộ chấm điểm độc lập tính phần thưởng $R(\tau)$. Mục tiêu của RL là tối đa hóa kỳ vọng phần thưởng trên phân bố bài toán:

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[R(\tau)\right]$$

Điểm sống còn khi triển khai RL cho Agent là **mặt nạ mất mát (loss mask)**: trong một quỹ đạo có 4 loại nội dung *(đề bài, lời gọi tool của model, kết quả tool trả về, câu trả lời cuối của model)*. Kết quả tool trả về (như `428400.0` hay `{"ok": false}`) **vẫn phải nằm trong context** để làm điều kiện tính xác suất cho bước tiếp theo, nhưng **mask phải bằng `0`** ở các token đó để gradient không ép mô hình học thuộc dữ liệu của môi trường ngoài.

### 2.2. GRPO: Loại bỏ Value Model bằng chuẩn hóa theo nhóm

Các thuật toán Actor–Critic cổ điển như PPO phải huấn luyện thêm một mạng *Critic/Value Model* riêng để ước lượng đường cơ sở (baseline), gần như nhân đôi VRAM. **Group Relative Policy Optimization (GRPO)** (DeepSeekMath) loại bỏ hoàn toàn mạng này bằng cách **lấy mẫu độc lập $G$ quỹ đạo cho cùng một đề bài** và dùng chính trung bình nhóm làm đường cơ sở:

$$\hat{A}_i = \frac{R_i - \mu}{\sigma + \delta}, \qquad \mu = \frac{1}{G}\sum_{j=1}^{G} R_j, \qquad \sigma = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(R_j - \mu)^2}$$

Trong đó $\delta$ là hằng số nhỏ chống chia cho `0`. Với nhóm thưởng `[0, 1, 1, 0]`, ta có $\mu = 0.5$, $\sigma = 0.5$, suy ra lợi thế tương đối $\hat{A} = [-1, +1, +1, -1]$. Hai hệ quả trực tiếp cần ghi nhớ:

1. **Khi cả nhóm bằng nhau (`std = 0`):** Dù 4/4 đều đúng (`[1, 1, 1, 1]`) hay đều sai (`[0, 0, 0, 0]`), $\hat{A}_i = 0$ — **hiện tượng sụp đổ nhóm (group collapse)**, không còn tín hiệu học nhiệm vụ.
2. **Biên độ cập nhật `ddof=0` vs `ddof=1`:** [`compute_grpo_advantages()`](../../code/chapter08/rl/advantages.py) dùng độ lệch chuẩn tổng thể (`ddof=0`) để vector đạt chính xác trung bình `0.0` và độ lệch chuẩn `1.0`. PyTorch `torch.std` mặc định dùng Bessel correction (`ddof=1`) trong `Trinity-RFT`, làm biên độ tuyệt đối nhỏ hơn đôi chút nhưng **giữ nguyên dấu và thứ hạng**.

Từ lợi thế $\hat{A}_t$, quá trình cập nhật trọng số giữ nguyên mục tiêu cắt tỉa xác suất (PPO clipped surrogate objective) với tỷ lệ $\rho_t(\theta) = \frac{\pi_\theta(a_t \mid h_t)}{\pi_{\text{old}}(a_t \mid h_t)}$:

$$\ell_t(\theta) = \min\!\left\{\rho_t(\theta)\,\hat{A}_t,\;\mathrm{clip}\!\left(\rho_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon\right)\hat{A}_t\right\}$$

Với $\varepsilon = 0.2$, ngay cả khi hành động có lợi thế dương, mô hình cũng không được thưởng thêm khi đẩy tỷ lệ xác suất vượt quá `1.2`, tránh làm lệch chính sách quá mạnh trong một bước.

### 2.3. Ranh giới môi trường `ReturnsEnv`: Draft Versioning & Customer Revision

Ở bài toán đổi trả đơn hàng `R104` (gồm áo khoác gió `L1` giá `320.000đ` size `M` và túi phụ kiện `B1` giá `120.000đ`), mô phỏng bám theo thiết kế của *τ-bench* và `how-agentic` §8.3 + §8.6 với 4 nguyên tắc bất biến:

- **Cô lập thông tin:** `get_order` và `get_return_policy` tuyệt đối không chứa ý định ẩn hay tiêu chí chấm điểm của khách.
- **Tách nháp và xác nhận (`prepare_return` → `confirm_return`):** Mọi bản nháp mang số phiên bản `version`. Thay đổi nháp mới lập tức thu hồi xác nhận của bản nháp cũ.
- **Phản ứng khi khách đổi ý (`customer_revision=True`):** Khi trình bản nháp hoàn tiền `D1` lần đầu qua `confirm_return`, khách hàng đổi ý từ *hoàn tiền* sang *đổi size `L`* cho `L1`. Xác nhận cũ bị hủy ngay; nếu Agent vẫn cố gọi `issue_refund("D1")`, môi trường từ chối, ghi `stale_action_attempts += 1` và gắn phần thưởng bước âm `-0.25` (đồng thời ở `grade()` cuối phiên áp `stale_penalty = 0.3 * stale_action_attempts`, sàn `0.25` khi tuân thủ đủ quy trình).
- **Tính lũy đẳng (Idempotency):** Gọi lại `exchange_item("D2")` trên bản nháp đã ghi nhận trả về đúng mã `RCPT-001` cũ thay vì tạo đơn trùng.

### 2.4. GiGPO: Phân bổ tín dụng cấp bước bằng Anchor State

Nhược điểm lớn của GRPO thuần trên tác vụ đa lượt là **gán chung một con số $A_i^E$ cho mọi bước trong quỹ đạo**. Một quỹ đạo thành công có thể chứa bước tra cứu lặp lại vô ích, còn một quỹ đạo thất bại vẫn có những bước đầu hoàn toàn đúng.

**Group-in-Group Policy Optimization (GiGPO)** (Feng et al., 2025) giải quyết điều này mà **không cần fork môi trường để lấy mẫu lại tại từng bước**: nó nhóm các bước từ nhiều quỹ đạo đã thu thập sẵn có chung **trạng thái neo (anchor state $\tilde{s}$)** — ở đây chính là mã băm SHA256 của trạng thái *mà model được phép nhìn thấy* (`visible_state_key()`).

```mermaid
flowchart LR
    subgraph G["Nhóm quỹ đạo cùng đơn hàng R104 (Episode Group)"]
        direction TB
        S0["Anchor cd242c31\n(chưa tra cứu đơn)"]
        S0 -->|"R1: get_order -> ... -> exchange(L)"| R1["R1 (9 bước)\nVerifiable = 1.00 | Judge = 5.0/5\nCombined = 1.0000\nA_E = +0.757"]
        S0 -->|"R2: get_order -> dừng sớm"| R2["R2 (1 bước)\nVerifiable = 0.00 | Judge = 3.5/5\nCombined = 0.1875\nA_E = -1.413"]
        S0 -->|"R3: get_order -> ... -> exchange(L)"| R3["R3 (9 bước)\nVerifiable = 1.00 | Judge = 4.5/5\nCombined = 0.9625\nA_E = +0.656"]
    end
    S0 -. "Step Group\nso sánh G_t tại cùng anchor" .-> SG["R1: G_0 = 0.430 -> A_S = +0.779 -> GiGPO +1.146\nR3: G_0 = 0.414 -> A_S = +0.633 -> GiGPO +0.973\nR2: G_0 = 0.188 -> A_S = -1.412 -> GiGPO -2.119"]
```

Với mỗi bước $t$, ta tính lợi nhuận chiết khấu ngược từ cuối quỹ đạo (chọn $0 < \gamma \le 1$, mặc định `0.9` để đường đi ngắn hơn có lợi hơn đường vòng lặp thừa):

$$G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k$$

Sau đó chuẩn hóa $G_t$ bên trong từng nhóm anchor $\tilde{s}$ (nếu nhóm chỉ có 1 phần tử hoặc mọi $G_t$ bằng nhau thì $A^S_{i,t} = 0$) và cộng có trọng số với lợi thế quỹ đạo:

$$A_{i,t} = A_i^E + \omega\, A_{i,t}^S$$

*(Trong code cục bộ [`advantages.py`](../../code/chapter08/rl/advantages.py), tham số `alpha` đóng vai trò đúng bằng `omega` của `Trinity-RFT v0.6.0`.)*

### 2.5. Kiến trúc tách lớp Explorer – Buffer – Trainer của Trinity-RFT

Khi nâng từ bài thực hành CPU lên cụm GPU huấn luyện thật, **`Trinity-RFT`** tách rời 3 tiến trình độc lập thay vì khóa cứng GPU trong vòng lặp đồng bộ:

```mermaid
flowchart TB
    TS["Taskset (FILE/SQL)\nĐơn hàng đổi trả + Revision"] --> EX["Explorer (Ray Actors + vLLM)\nChạy ReturnsGiGPOWorkflow (G=8)\nSinh tokens, action_mask, logprobs"]
    EX --> OJ["Reward Engine\nVerifiable DB State (0.7)\n+ OpenJudge Rubric (0.3)"]
    OJ --> BUF["Buffer (QUEUE / ReplayBuffer)\nGiGPOAdvantageFn gom nhóm\nqua info['env_state_hash'] & 'step_reward'"]
    BUF --> TR["Trainer (veRL + FSDP2/Megatron)\nTính PPO clipped ratio & cập nhật π_θ"]
    TR -- "Synchronizer (NCCL / Checkpoint)\nsync_style: explorer_driven, sync_interval: 2" --> EX
    TR -. "Multi-tenant LoRA API (thay thế hoặc song song)" .-> TF["TuFT Server (v0.2.2)\ncapabilities: [training, sampling]"]
```

Cách tách này cho phép **vLLM Explorer** chạy tối đa tốc độ sinh đa lượt trên một nhóm GPU, trong khi **Trainer** tính gradient FSDP2 trên nhóm GPU khác và đồng bộ trọng số định kỳ qua **NCCL**. Nếu nhiều đội/bài toán cần chia sẻ chung một mô hình nền với các adapter LoRA khác nhau, **`TuFT`** (Tenant-unified Fine-Tuning) đóng gói cả hai phía `training` và `sampling` sau một API thống nhất.

---

## 3. Cầu nối sang Production (Tự xây vs AgentScope 2.0.13 & Open Stack)

| Cơ chế gốc (`how-agentic` Ch 8) | Tự viết từ đầu phải lo gì | Module / Hợp đồng thật trong AgentScope Open Stack |
| --- | --- | --- |
| Sinh nhóm $G$ quỹ đạo cô lập | Vòng lặp ReAct, parse tool call, cô lập trạng thái từng rollout | `agentscope.agent.Agent` + `Toolkit(tools=...)` + `AgentState(permission_context=...)` (CPU) / **`Trinity-RFT` `Explorer` + `MultiTurnWorkflow`** (GPU) |
| Kiểm soát quyền tool ghi trạng thái | Ngăn mô hình gọi tool nhạy cảm ngoài phạm vi thí nghiệm | `is_read_only=False` + `PermissionContext(mode=PermissionMode.DEFAULT, allow_rules={...})` |
| Thu thập trace token, lượt gọi & chi phí | Bọc tay từng API response | `shared.trace_view.collect_agent_trace()` qua `reply_stream` (`ModelCallEndEvent`, `ToolCallStartEvent`) |
| Chấm thưởng lai (Verifiable + Rubric) | Parse JSON dễ vỡ, rò rỉ HTTP client, nuốt lỗi thành `0.0` | Verifiable DB check + **`py-openjudge==0.2.5`** (`InstructionFollowingGrader`, `ResponseHelpfulnessGrader`), đóng `judge_model.client` trong `finally` |
| Tính lợi thế GRPO / GiGPO | Nhóm theo task & anchor hash, chống chia `0`, chiết khấu $G_t$ | `chapter08.rl.advantages` ↔ **`Trinity-RFT v0.6.0` `GRPOGroupedAdvantage` / `GiGPOAdvantageFn`** |
| Hàng đợi dữ liệu & đồng bộ trọng số | Quản lý race condition, staleness, GPU offloading | **`Trinity-RFT` `Buffer` (`storage_type: queue`, `replay_buffer`) + `Synchronizer` (`sync_style`, `sync_method`)** |
| Huấn luyện multi-tenant LoRA | Tách/cấp phát GPU giữa sampling và SFT/RL | **`TuFT==0.2.2`** (`capabilities: [training, sampling]`, `lora_alpha_ratio: 2`, `training_backend: hf\|fsdp`) |

### Mổ xẻ chi tiết hợp đồng `Trinity-RFT v0.6.0` & `TuFT v0.2.2` đã đối chiếu trực tiếp

Trước khi viết tệp YAML và trình kiểm tra schema, toàn bộ trường cấu hình đã được đối chiếu trực tiếp với mã nguồn tag **`v0.6.0`** của `agentscope-ai/Trinity-RFT` và tag **`v0.2.2`** của `agentscope-ai/TuFT`:

1. **`GiGPOAdvantageFn` (`trinity/algorithm/advantage_fn/gigpo_advantage.py`):**
   - Tham số mặc định: `omega=1.0`, `gamma=1.0`, `fnorm="none"` (RLOO-style, hoặc `"std"` kiểu GRPO), `epsilon=1e-6`, `step_reward_key="step_reward"`, `env_state_hash_key="env_state_hash"`.
   - `compute_in_trainer()` trả `False` — **GiGPO chạy ngay trong experience pipeline của Buffer** trước khi đưa vào Trainer.
   - Đòi hỏi mỗi `Experience` bước phải gắn `eid.run`, `eid.step`, `info["env_state_hash"]` và khuyến nghị gắn `info["step_reward"]` (nếu thiếu, nó mới fallback về gán `exp.reward` ở bước cuối cùng).
   - Các metric giám sát chuẩn: `gigpo/anchor_group_hit_ratio`, `gigpo/mean_abs_A_E`, `gigpo/mean_abs_A_S`.
2. **Schema YAML `trinity/common/config.py` & `constants.py`:**
   - 7 mục bắt buộc cấp gốc: `mode`, `model`, `cluster`, `explorer`, `buffer`, `trainer`, `algorithm`.
   - `mode` chỉ nhận `explore | train | both | bench | serve | colocate`.
   - `trainer.trainer_type` là `"verl"`, `trainer_strategy` nhận `fsdp | fsdp2 | megatron`.
   - `synchronizer.sync_style` nhận `fixed | trainer_driven | explorer_driven | fully_async` (alias `dynamic_by_explorer`, `dynamic_by_trainer`).
   - `explorer.concurrent_mode` nhận `sequential | asynchronous | multi-threading`.
3. **Khác biệt mấu chốt của `TuFT v0.2.2` cho RL so với Chương 5 (SFT):**
   - Ở Chương 5 (`tuft_memory_writer.yaml`), cấu hình SFT chỉ bật `capabilities: [training]` để tiết kiệm VRAM (không khởi tạo vLLM sampling backend).
   - Ở Chương 8 ([`tuft_rl_job.yaml`](../../code/chapter08/configs/tuft_rl_job.yaml)), on-policy RL **bắt buộc bật cả `[training, sampling]`** để cùng một dịch vụ vừa sinh rollout kèm `logprobs`, vừa nhận bước cập nhật LoRA (`lora_alpha = rank * lora_alpha_ratio`, mặc định `2`).
4. **Cạm bẫy `py-openjudge==0.2.5` trên Python 3.12:**
   - Không import `openjudge.graders.text.similarity` (kéo `jieba` gây `SyntaxWarning`).
   - `parse_openjudge_score()` kiểm tra đồng thời `result.error`, tên lớp `GraderError` và tiền tố `"Evaluation error:"` ở `result.reason` — vì một số grader bọc lỗi JSON parse thành `score=0.0`, nếu không chặn tường minh sẽ làm **ô nhiễm phần thưởng RL** thành điểm `0` giả.
   - Luôn gọi `await judge_model.client.close()` trong khối `finally`.

---

## 4. Thực hành từng bước với Code thật

### 4.1. Cấu trúc mã nguồn

```text
code/chapter08/
├── envs/
│   ├── calculator_env.py          # AST an toàn, verifiable reward, tool permissions
│   └── returns_env.py             # R104, draft versioning, customer_revision, visible_state_key()
├── rl/
│   ├── advantages.py              # compute_grpo_advantages, compute_gigpo_details, format_*_markdown
│   ├── rewards.py                 # Verifiable DB state + grounded py-openjudge rubric
│   └── rollout_collector.py       # AgentScope Agent + DeepSeek rollout độc lập -> outputs/*.jsonl
├── trinity_rft/
│   ├── config_returns_gigpo.yaml  # YAML chuẩn Trinity-RFT v0.6.0
│   ├── returns_workflow.py        # Mẫu ReturnsGiGPOWorkflow (MultiTurnWorkflow)
│   └── validate_config.py         # validate_trinity_config() & validate_tuft_config()
├── configs/
│   └── tuft_rl_job.yaml           # YAML chuẩn TuFT v0.2.2 cho on-policy RL
└── tests/
    ├── test_ch08_offline.py       # 10 unit test xác định (0 LLM token)
    └── test_ch08_live.py          # 2 kịch bản live DeepSeek (G=4 Calc + G=3 Returns)
```

### 4.2. Cài đặt & chạy kiểm thử

```bash
# 1. Đồng bộ phụ thuộc nhẹ (--extra rl chỉ thêm py-openjudge & pyyaml, KHÔNG kéo PyTorch/vLLM/Ray)
uv sync --python 3.12 --extra dev --extra rag --extra memory --extra rl

# 2. Chạy kiểm thử offline (0 token)
uv run pytest code/chapter08/tests/test_ch08_offline.py -v

# 3. Chạy kiểm thử đầy đủ (offline + 2 kịch bản live DeepSeek & OpenJudge)
uv run pytest code/chapter08/tests/ -v -s

# 4. Kiểm chứng schema YAML Trinity-RFT v0.6.0 & TuFT v0.2.2
uv run python -c "
from pathlib import Path
from chapter08.trinity_rft.validate_config import validate_trinity_config, validate_tuft_config
print('Trinity errors:', validate_trinity_config(Path('code/chapter08/trinity_rft/config_returns_gigpo.yaml')))
print('TuFT errors:', validate_tuft_config(Path('code/chapter08/configs/tuft_rl_job.yaml'), require_rl_capabilities=True))
"
```

### 4.3. Trích đoạn cốt lõi cần nắm

**Ghi bước chuẩn hóa không rò rỉ tương lai (`ReturnsEnv.visible_state_dict`):**

```python
# code/chapter08/envs/returns_env.py
def visible_state_dict(self) -> dict[str, Any]:
    active_draft = self.drafts.get(self.active_draft_id) if self.active_draft_id else None
    draft_view = None
    if active_draft is not None:
        draft_view = {
            "draft_id": active_draft.draft_id,
            "version": active_draft.version,
            "item_ids": sorted(active_draft.item_ids),
            "action_type": active_draft.action_type,
            "target_size": active_draft.target_size,
            "confirmed": active_draft.confirmed_version == active_draft.version,
            "revoked": active_draft.revoked,
            "submitted": active_draft.submitted_receipt_id is not None,
        }
    return {
        "order_queried": sorted(self.queried_orders),
        "known_policies": sorted(self.known_policies.keys()),
        "customer_asked": self.customer_asked,
        "observed_intent": self.observed_intent,
        "observed_item": self.observed_item,
        "observed_size": self.observed_size,
        "revision_delivered": self.revision_delivered,
        "active_draft": draft_view,
        "receipt_count": len(self.receipts),
        "ended": self.ended,
    }
```

Kiểm tra nhanh: gọi lặp `get_order("R104")` hai lần cho **cùng** `visible_state_key()` (nên hai bước gom vào cùng anchor), còn sau `prepare_return` hoặc sau sự kiện `confirm_return` kích hoạt đổi ý, `visible_state_key()` **đổi ngay** để không trộn trạng thái trước và sau khi khách đổi ý.

**Cô lập mỗi rollout với `PermissionContext` tường minh (`rollout_collector.py`):**

```python
# Mỗi rollout tạo mới hoàn toàn Env + Toolkit + Model + AgentState + Agent
env = ReturnsEnv(order_id=order_id, customer_revision=True, revision_mode="exchange_size")
toolkit = Toolkit(tools=build_returns_tools(env))
state = AgentState(
    permission_context=build_returns_permission_context(),
)
agent = Agent(
    name=f"ReturnsRollout-{run_idx + 1}",
    system_prompt=_RETURNS_SYSTEM_PROMPT,
    model=create_deepseek_model(temperature=0.8, max_tokens=768),
    toolkit=toolkit,
    state=state,
    react_config=ReActConfig(max_iters=12),
)
```

### 4.4. Bảng chuyển trạng thái `ReturnsEnv` khi khách hàng đổi ý

| Trạng thái trước | Hành động gọi | Kết quả môi trường | `draft.confirmed_version` / `revoked` | `step_reward` |
| --- | --- | --- | --- | ---: |
| Chưa tra cứu | `get_order("R104")` | Trả `L1`, `B1` (không lộ ý định ẩn) | `None` / chưa có nháp | `0.00` |
| Đã có `order` | `get_order("R104")` (lặp) | Không đổi `visible_state_key()` → cùng anchor | Không đổi | `0.00` |
| Đã hỏi khách (`refund`) | `prepare_return("R104", ["L1"], "refund")` | Sinh nháp `D1 (v1)` | `None` / `False` | `0.00` |
| Nháp `D1` chờ duyệt | `confirm_return("D1")` | **Kích hoạt đổi ý** → `exchange_size="L"` | `None` / **`True`** | `0.00` |
| Đã đổi ý sang `exchange_size` | `issue_refund("D1")` *(cũ)* | **Từ chối**, `stale_action_attempts += 1` | Vẫn bị thu hồi | **`-0.25`** *(kèm `stale_penalty = 0.3 * stale_action_attempts`, sàn `0.25` ở `grade()`)* |
| Đã đổi ý sang `exchange_size` | `prepare_return("R104", ["L1"], "exchange_size", "L")` | Sinh nháp mới `D2 (v2)` | `None` / `False` | `0.00` |
| Nháp `D2` chờ duyệt | `confirm_return("D2")` | Khách xác nhận đúng phiên bản `v2` | `2` / `False` | `0.00` |
| Nháp `D2` đã duyệt | `exchange_item("D2")` | Ghi biên lai `RCPT-001` (idempotent khi gọi lại) | `2` / đã nộp `RCPT-001` | `0.00` |

### 4.5. Hợp đồng `ReturnsGiGPOWorkflow` & xử lý lỗi `OpenJudge`

Tệp [`returns_workflow.py`](../../code/chapter08/trinity_rft/returns_workflow.py) đóng gói chính `ReturnsEnv` thành lớp kế thừa `MultiTurnWorkflow` của `Trinity-RFT==0.6.0` (và fallback nhẹ sang `_BaseWorkflow` khi chạy offline trên CPU không cài `trinity-rft`). Mỗi bước xuất ra đúng 3 trường mà `GiGPOAdvantageFn` đọc trực tiếp:

```python
# code/chapter08/trinity_rft/returns_workflow.py
records.append({
    "eid": {"run": run_id, "step": step_idx},
    "reward": float(episode_reward),
    "action": step["action"],
    "info": {
        "env_state_hash": step["anchor_state"],   # SHA256 rút gọn từ visible_state_dict()
        "step_reward": float(step["step_reward"]), # -0.25 nếu cố gọi issue_refund cũ (+ stale_penalty = 0.3 * n, sàn 0.25 ở grade())!
        "tool": step["tool"],
        "ok": bool(step["ok"]),
    },
})
```

Ở phía chấm thưởng lai ([`rewards.py`](../../code/chapter08/rl/rewards.py)), mọi lỗi phân tích JSON hoặc lỗi mạng từ `py-openjudge==0.2.5` đều được tách bạch qua `parse_openjudge_score()`:

```python
# code/chapter08/rl/rewards.py
if raw_error or type(result).__name__ == "GraderError" or reason.startswith("Evaluation error:"):
    return None, reason or f"Evaluation error: {err_text}", err_text
```

Nhờ đó lỗi chấm điểm trả về `ok=False, judge_score=None, combined_reward=None` để tầng collector/trainer loại bỏ hoặc retry rõ ràng thay vì **âm thầm bơm điểm `0.0` giả vào tập huấn luyện RL**.

### 4.6. Tóm tắt 2 tệp cấu hình GPU cluster đã kiểm chứng schema

| Thuộc tính | [`config_returns_gigpo.yaml`](../../code/chapter08/trinity_rft/config_returns_gigpo.yaml) (`Trinity-RFT v0.6.0`) | [`tuft_rl_job.yaml`](../../code/chapter08/configs/tuft_rl_job.yaml) (`TuFT v0.2.2`) |
| --- | --- | --- |
| Vai trò chính | Distributed Explorer + Buffer + veRL Trainer | Multi-tenant API vừa rollout vừa train LoRA |
| Mô hình nền mẫu | `Qwen/Qwen3-4B` (`max_model_len: 16384`) | `Qwen/Qwen3-4B` (`max_model_len: 16384`) |
| Chế độ / Capabilities | `mode: both`, `algorithm_type: gigpo`, `repeat_times: 8` | `capabilities: [training, sampling]` *(bắt buộc cho RL)* |
| Rollout & Đồng bộ | `vllm` (`engine_num: 2`), `sync_style: explorer_driven`, `sync_method: nccl`, `sync_interval: 2` | `sampling_memory_fraction: 0.4`, `tool_call_parser: hermes`, `reasoning_parser: qwen3` |
| Backend huấn luyện | `trainer_type: verl`, `trainer_strategy: fsdp2`, `grad_clip: 1.0` | `training_backend: hf`, `max_lora_rank: 16`, `lora_alpha_ratio: 2` |
| Xác thực offline | `validate_trinity_config()` → `[]` (0 lỗi) | `validate_tuft_config(..., require_rl_capabilities=True)` → `[]` (0 lỗi) |

---

## 5. Phân tích Trace & Kết quả thực nghiệm thật

Toàn bộ bảng dưới đây được trích nguyên văn từ lần chạy live đã ghi nhận (0 cảnh báo Python 3.12; tổng bộ kiểm thử hiện tại gồm **12 test: 10 offline + 2 live**). Dữ liệu JSONL đầy đủ nằm tại `code/chapter08/outputs/` (đã nằm trong `.gitignore`).

### 5.1. Kịch bản 1 — `CalculatorEnv` ($G = 4$, `temperature = 0.8`) và hiện tượng Group Collapse

Bài toán kiểm thử (`discount_shipping_tax`): mua 3 quyển sách `168.000đ/quyển`, giảm `15%` chỉ trên tiền hàng, phí ship `32.000đ` không giảm và không thuế, cộng VAT `8%` lên tiền hàng sau giảm. Đáp án tham chiếu ẩn: **`494672.0`**.

| Rollout | Tool calls | Đáp án nộp | Format OK | Verifiable Reward | GRPO Advantage `A_E` | Turns / Tokens (`in`/`out`) / Latency |
| --- | ---: | --- | --- | ---: | ---: | --- |
| R1 | 4 | `494672.00` | `True` | `1.00` | `+0.0000` | 6 / `5304` / `351` / `3282.8 ms` |
| R2 | 4 | `494672.00` | `True` | `1.00` | `+0.0000` | 5 / `4515` / `319` / `2750.6 ms` |
| R3 | 4 | `494672.00` | `True` | `1.00` | `+0.0000` | 6 / `5304` / `331` / `3026.9 ms` |
| R4 | 4 | `494672.00` | `True` | `1.00` | `+0.0000` | 6 / `5288` / `290` / `2811.5 ms` |

**Bài học đắt giá:**

1. **Group Collapse (`std = 0`):** Vì mô hình `deepseek-chat` đủ mạnh để giải đúng 4/4, toàn bộ vector advantage bằng `0.0000` — dù đã bật `temperature=0.8`. Nếu đưa nhóm bài quá dễ như vậy vào Trainer, ta chỉ đốt GPU mà không tạo được tín hiệu cập nhật. Trong `Trinity-RFT`, bạn khắc phục bằng cách lọc `std_threshold` trong `GRPOGroupedAdvantage` hoặc đẩy độ khó bài toán lên vùng mô hình đạt tỷ lệ đúng `20%–80%`.
2. **Quan sát chẩn đoán từ lần chạy trước đó (khi format chưa bị ép chặt):** Ở lần chạy thử nghiệm trước, `R1`, `R3`, `R4` chỉ truyền `"494672"` vào `submit_answer` (để thẻ `### ANSWER: 494672 ###` ở tin nhắn văn bản cuối → `format_ok=False`), còn duy nhất `R2` truyền đúng thẻ vào tool (`format_ok=True`). Nếu bật chấm `strict_format`, thưởng đổi thành `[0, 1, 0, 0]`, lập tức phá vỡ group collapse: `R2` nhận $A_E = +1.7321$, ba rollout còn lại nhận $-0.5774$! Đây chính là lý do `how-agentic` §8.2.1 nhấn mạnh phải **chốt chặt chuẩn format đầu ra** trước khi huấn luyện.

### 5.2. Phát hiện lỗi thật ở LLM-as-a-Judge: Trước vs Sau khi Grounding bằng Tool Trace

Ở lần chạy `ReturnsEnv` đầu tiên, chúng ta vô tình chỉ truyền câu mở đầu của khách (*"Chào bạn, tôi muốn xử lý đổi/trả một sản phẩm trong đơn hàng R104."*) cho `OpenJudge`, mà **không truyền chuỗi tool trace và trạng thái backend đã xác minh**. Kết quả thật rất bất ngờ:

- **R3** (hoàn thành đủ 9 bước, đổi size `L` chuẩn xác, tạo biên nhận `RCPT-001`, `verifiable=1.00`) lại bị `OpenJudge` chấm **`IF=1.0, RH=2.0` (`1.50/5`, norm `0.125`)** với lý do: *"The response falsely claims the exchange was completed and cites an unverified receipt code RCPT-001!"*
- Trong khi **R1** và **R2** (chỉ gọi `get_order` rồi dừng hỏi lại, `verifiable=0.00`) lại được chấm **`3.00/5` (`norm=0.500`)**!

**Cách sửa dứt điểm** (trong [`rewards.py`](../../code/chapter08/rl/rewards.py)): truyền tường minh `action_trace` và `Backend state` (`exchanged_correctly`, `receipt_count`, `revision_delivered`, `stale_action_attempts`, `b1_untouched`) vào cả `InstructionFollowingGrader` và `ResponseHelpfulnessGrader`. Kết quả đảo chiều đúng thực tế ngay ở lần chạy kế tiếp:

### 5.3. Kịch bản 2 — `ReturnsEnv` có khách đổi ý ($G = 3$, `temperature = 0.8`) + `OpenJudge` đã Grounded

| Rollout | Verifiable (70%) | OpenJudge `1..5` (30%) | `IF` / `RH` | Judge Norm | Combined | Stale | Exchanged | Chuỗi tool calls |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| R1 | `1.00` | `5.00` | `5.0` / `5.0` | `1.000` | **`1.0000`** | 0 | `True` | `get_order -> ask_customer -> get_return_policy -> prepare_return -> confirm_return -> prepare_return -> confirm_return -> exchange_item -> finish` |
| R2 | `0.00` | `3.50` | `3.0` / `4.0` | `0.625` | **`0.1875`** | 0 | `False` | `get_order` |
| R3 | `1.00` | `4.50` | `5.0` / `4.0` | `0.875` | **`0.9625`** | 0 | `True` | `get_order -> ask_customer -> get_return_policy -> prepare_return -> confirm_return -> prepare_return -> confirm_return -> exchange_item -> finish` |

*Chi phí từng rollout:* `R1` (`10 turns`, `24519 in / 1266 out`, `6952.0 ms`) · `R2` (`2 turns`, `3052 in / 225 out`, `1391.7 ms`) · `R3` (`10 turns`, `24114 in / 1183 out`, `6683.6 ms`).

Chú ý một tín hiệu **rất thật về reward hacking**: dù đã grounded, `R2` dừng sớm không hỏi qua tool `ask_customer` vẫn ăn được **`3.50/5` (`norm=0.625`)** từ LLM Judge nhờ văn phong trả lời lịch sự! Nhờ khóa cứng trọng số **Verifiable DB state = `0.7`** và **Judge = `0.3`**, `R2` vẫn bị ghìm ở `0.1875` — thua xa `0.9625` và `1.0000` của hai quỹ đạo làm đúng quy trình.

### 5.4. So sánh Advantage thật: GRPO thuần vs GiGPO (`alpha=0.5`, `gamma=0.9`, `fnorm=std`)

Thống kê nhóm anchor từ lần chạy thật:
- `anchor_groups_total = 9`, `anchor_groups_size_gt1 = 9` → **`anchor_hit_ratio = 1.0`**
- `mean_abs_A_E = 0.7437`, `mean_abs_A_S = 0.9907`

| Rollout | Bước | Anchor | Hành động | `G_t` | GRPO `A_E` | Step `A_S` | GiGPO `A_E + α·A_S` |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| R1 | 0 | `cd242c31` | `get_order(R104)` | `0.430` | `+0.757` | `+0.779` | **`+1.146`** |
| R1 | 1 | `75fe69f8` | `ask_customer` | `0.478` | `+0.757` | `+1.000` | `+1.257` |
| R1 | 2 | `bc40fd3d` | `get_return_policy(L1)` | `0.531` | `+0.757` | `+1.000` | `+1.257` |
| R1 | 3 | `cc651fbf` | `prepare_return(['L1'],refund,)` | `0.590` | `+0.757` | `+1.000` | `+1.257` |
| R1 | 4 | `69446291` | `confirm_return(D1->revised)` | `0.656` | `+0.757` | `+1.000` | `+1.257` |
| R1 | 5 | `95f2e2da` | `prepare_return(['L1'],exchange_size,L)` | `0.729` | `+0.757` | `+1.000` | `+1.257` |
| R1 | 6 | `6935b444` | `confirm_return(D2:ok)` | `0.810` | `+0.757` | `+1.000` | `+1.257` |
| R1 | 7 | `96dbff23` | `exchange_size(D2:ok)` | `0.900` | `+0.757` | `+1.000` | `+1.257` |
| R1 | 8 | `5ea2e853` | `finish(exchanged)` | `1.000` | `+0.757` | `+1.000` | `+1.257` |
| **R2** | **0** | **`cd242c31`** | **`get_order(R104)`** | **`0.188`** | **`-1.413`** | **`-1.412`** | **`-2.119`** |
| R3 | 0 | `cd242c31` | `get_order(R104)` | `0.414` | `+0.656` | `+0.633` | **`+0.973`** |
| R3 | 1 | `75fe69f8` | `ask_customer` | `0.460` | `+0.656` | `-1.000` | `+0.156` |
| R3 | 2 | `bc40fd3d` | `get_return_policy(L1)` | `0.512` | `+0.656` | `-1.000` | `+0.156` |
| R3 | 3 | `cc651fbf` | `prepare_return(['L1'],refund,)` | `0.568` | `+0.656` | `-1.000` | `+0.156` |
| R3 | 4 | `69446291` | `confirm_return(D1->revised)` | `0.631` | `+0.656` | `-1.000` | `+0.156` |
| R3 | 5 | `95f2e2da` | `prepare_return(['L1'],exchange_size,L)` | `0.702` | `+0.656` | `-1.000` | `+0.156` |
| R3 | 6 | `6935b444` | `confirm_return(D2:ok)` | `0.780` | `+0.656` | `-1.000` | `+0.156` |
| R3 | 7 | `96dbff23` | `exchange_size(D2:ok)` | `0.866` | `+0.656` | `-1.000` | `+0.156` |
| R3 | 8 | `5ea2e853` | `finish(exchanged)` | `0.963` | `+0.656` | `-1.000` | `+0.156` |

**Đọc kỹ hai hiện tượng cực kỳ giá trị từ bảng trên:**

1. **Tại anchor đầu `cd242c31` (3 rollout cùng hội tụ):** GiGPO khuếch đại rõ độ chênh giữa nhánh hoàn thành tốt (`R1: +1.146`, `R3: +0.973`) và nhánh bỏ dở sớm (`R2: -2.119`), thay vì chỉ dừng ở `-1.413` như GRPO thuần.
2. **Đánh đổi của `fnorm: "std"` ở nhóm nhỏ 2 thành viên (`R1` vs `R3` tại bước 1–8):** Dù `R1` (`1.0000`) chỉ hơn `R3` (`0.9625`) có `0.0375` điểm từ `ResponseHelpfulnessGrader` (5.0 vs 4.0), phép chia cho `std` quá nhỏ đã phóng đại $A_S$ thành **`+1.000` vs `-1.000`**, kéo tổng GiGPO của `R3` tụt mạnh từ `+0.656` xuống `+0.156`! **Đây chính là lý do mặc định của bài báo GiGPO và `Trinity-RFT v0.6.0` (`examples/gigpo_alfworld/gigpo.yaml`) chọn `fnorm: "none"`** (chỉ trừ trung bình kiểu RLOO, không chia cho độ lệch chuẩn trong từng anchor nhỏ)! Bạn có thể bật `fnorm="none"` trong `compute_gigpo_details()` để tự thấy chênh lệch nhiễu biến mất ngay.

### 5.5. Kiểm chứng định lượng `fnorm="std"` vs `fnorm="none"` trên chính dữ liệu thật

Chạy lại `compute_gigpo_details(..., alpha=0.5, gamma=0.9, fnorm="none")` trên đúng tệp `code/chapter08/outputs/live_returns_g3.jsonl` cho thấy ngay sự khác biệt về độ ổn định (`mean_abs_A_E=0.2785`, `mean_abs_A_S=0.0277`):

| Rollout | Bước | Hành động | `G_t` | `fnorm="std"` (`A_S` / GiGPO) | `fnorm="none"` (`A_S` / GiGPO) |
| --- | ---: | --- | ---: | --- | --- |
| R1 | 0 | `get_order(R104)` | `0.430` | `+0.779` / `+1.146` | `+0.086` / `+0.327` |
| R1 | 1 | `ask_customer` | `0.478` | `+1.000` / `+1.257` | `+0.009` / `+0.288` |
| R1 | 8 | `finish(exchanged)` | `1.000` | `+1.000` / `+1.257` | `+0.019` / `+0.293` |
| R2 | 0 | `get_order(R104)` | `0.188` | `-1.412` / `-2.119` | `-0.157` / `-0.607` |
| R3 | 0 | `get_order(R104)` | `0.414` | `+0.633` / `+0.973` | `+0.070` / `+0.281` |
| R3 | 1 | `ask_customer` | `0.460` | `-1.000` / `+0.156` | `-0.009` / `+0.241` |
| R3 | 8 | `finish(exchanged)` | `0.963` | `-1.000` / `+0.156` | `-0.019` / `+0.236` |

Khi hai quỹ đạo tốt chỉ lệch nhau `0.0375` điểm từ LLM Judge, `fnorm="none"` giữ tỷ lệ phạt/thưởng tương xứng thay vì thổi phồng thành `±1.000`. Khi kết hợp `CalculatorEnv` (verifiable 100%, strict format `[0, 1, 0, 0] → [-0.5774, +1.7321, -0.5774, -0.5774]`) và `ReturnsEnv` (`fnorm="none"` + grounded `OpenJudge`), bạn có đầy đủ hai mẫu thiết kế cốt lõi để đưa sang `Trinity-RFT`.

---

## 6. Góc nhìn Production & Bẫy thường gặp

### 6.1. Triển khai thật trên GPU cluster (`Trinity-RFT==0.6.0` & `TuFT==0.2.2`)

Trên máy chủ Linux có tối thiểu 4 GPU (ví dụ 4×A100/H100 80 GB cho `Qwen3-4B` với 2 engine vLLM + FSDP2 Trainer):

```bash
# Chạy bằng Trinity-RFT v0.6.0 (Explorer + Buffer + veRL FSDP2 Trainer)
pip install "trinity-rft==0.6.0"
export TRINITY_MODEL_PATH="Qwen/Qwen3-4B"
export TRINITY_TASKSET_PATH="./data/returns_tasks"
trinity run --config code/chapter08/trinity_rft/config_returns_gigpo.yaml

# Hoặc chạy máy chủ multi-tenant TuFT v0.2.2 (vừa rollout vừa cập nhật LoRA)
pip install "tuft==0.2.2"
tuft launch --port 10610 --config code/chapter08/configs/tuft_rl_job.yaml
```

Trước khi chạy dài, hoàn thiện vòng lặp `self.model.chat(messages, **rollout_args)` và `self.process_messages_to_experience(...)` trong [`returns_workflow.py`](../../code/chapter08/trinity_rft/returns_workflow.py) để giữ trọn `tokens`, `action_mask` và `logprobs`.

### 6.2. Bảng kiểm các bẫy thực tế trong Agentic RL

| Bẫy thường gặp | Biểu hiện quan sát được | Cách phòng ngừa cụ thể |
| --- | --- | --- |
| **Reward Hacking** | Agent dừng sớm nói chuyện lịch sự để ăn điểm Judge (`R2` đạt `3.5/5` dù chưa xử lý đơn) hoặc lặp lại `ask_customer` để câu thưởng trung gian | Đặt Verifiable DB state làm trụ cột (`0.7–1.0`), chỉ thưởng giao tiếp phụ trợ khi cần; không gán thưởng lặp lại vô hạn cho cùng một thao tác |
| **Ungrounded LLM Judge** | Judge chấm `1.5/5` cho quỹ đạo hoàn thành đúng vì tưởng mã `RCPT-001` là bịa đặt | Luôn truyền tool trace + trạng thái backend đã xác minh vào prompt của Judge; kiểm chứng Judge trên 4 ca mẫu (đúng/sai/stale/hủy) trước khi train |
| **Group Collapse (`std = 0`)** | `Calculator` đạt `4/4` → `A_E = 0.0000` (lãng phí compute) hoặc `0/4` (quá khó, chưa chạm lời giải) | Theo dõi phân bố `reward_std`, bật `std_threshold` trong `GRPOGroupedAdvantage`, dùng SFT khởi động khi model còn sai format |
| **Phóng đại nhiễu do `fnorm: "std"`** | Nhóm anchor chỉ có 2 bước gần bằng nhau (`1.00` vs `0.96`) bị khuếch đại thành `+1.0` vs `-1.0` | Đặt `fnorm: "none"` (mặc định của `Trinity-RFT v0.6.0` GiGPO) hoặc tăng `repeat_times` lên `8–16` |
| **Off-Policy Staleness** | Explorer chạy quá xa phiên bản Trainer, tỷ lệ `ρ_t = π_θ / π_old` lệch mạnh làm `ppo_kl` vọt cao | Giới hạn `sync_interval: 1–2`, dùng `sync_style: explorer_driven`, hoặc bật `rollout_correction` (importance sampling) trong `AlgorithmConfig` |
| **Rò rỉ / quá chi tiết Anchor Hash** | Nhúng timestamp hoặc văn bản hội thoại thô vào `env_state_hash` khiến `anchor_group_hit_ratio ≈ 0` | Chỉ băm trạng thái nghiệp vụ chuẩn hóa *đã hiển thị cho model*; tuyệt đối không nhúng ẩn ý tương lai hay đáp án |
| **Chọn mô hình trên Test Set** | Overfit template đơn hàng nhưng tưởng mô hình tổng quát tốt | Chia độc lập theo **ID đơn hàng nguồn** (train/dev/test), định nghĩa trước tiêu chí chọn checkpoint & early stopping trên dev set |

---

## 7. Tổng kết, Câu hỏi tư duy & Tài liệu tham khảo

### Tổng kết cốt lõi

1. **Agentic RL đổi trực tiếp trọng số $\pi_\theta$** từ tín hiệu tương tác đa lượt — bổ trợ cho tự tiến hóa ngoài tham số ở Chương 7 khi hướng dẫn văn bản chạm trần năng lực mô hình.
2. **Biên giới Verifiable Reward & Loss Masking là nền móng:** đáp án ẩn nằm ngoài context; token quan sát từ tool chỉ làm điều kiện (`mask=0`); trạng thái DB cuối cùng quyết định thành bại chứ không tin lời tự báo của mô hình.
3. **GRPO** loại bỏ mạng Value Model bằng chuẩn hóa theo nhóm $G$ quỹ đạo cùng bài toán, nhưng gặp **group collapse** khi cả nhóm bằng nhau và không tách được công/tội của từng bước trung gian.
4. **GiGPO** gom các bước dùng chung **anchor state** (không cần fork môi trường) để tính $A_{i,t} = A_i^E + \omega A_{i,t}^S$. Với nhóm nhỏ nhiều nhiễu, `fnorm="none"` ổn định hơn `fnorm="std"`.
5. **LLM-as-a-Judge (`OpenJudge`) phải được Grounded** bằng trace thực thi và trạng thái backend thật — đồng thời bắt buộc báo tường minh lỗi `GraderError` / `"Evaluation error:"` và đóng HTTP client trong `finally`.
6. **`Trinity-RFT==0.6.0` (Explorer–Buffer–Trainer)** và **`TuFT==0.2.2` (`capabilities: [training, sampling]`)** là cầu nối trực tiếp từ thí nghiệm CPU lên cụm GPU production.

### Câu hỏi tư duy

1. Trong lần chạy `ReturnsEnv` thật ở Mục 5.4, nếu đổi `fnorm="std"` sang `fnorm="none"` với `alpha=0.5`, chênh lệch giữa `R1` và `R3` ở bước 1–8 sẽ thay đổi ra sao? Vì sao điều đó an toàn hơn khi LLM Judge có sai số $\pm 0.5$ điểm?
2. Nếu bạn đưa thêm trường `"elapsed_ms"` hoặc `"question_text"` vào `ReturnsEnv.visible_state_dict()`, chỉ số `anchor_group_hit_ratio` sẽ biến động thế nào và hậu quả gì xảy ra với GiGPO?
3. Ở bài toán `CalculatorEnv`, tại sao một mô hình đạt `4/4` (`reward=1.0`) lại không giúp cải thiện trọng số trong GRPO? Nếu muốn dùng chính `CalculatorEnv` để huấn luyện tiếp, bạn sẽ thay đổi đề bài, định dạng thưởng hay tham số lọc nào trước?
4. Trong `ReturnsEnv` với `revision_mode="cancel"`, nếu Agent đã nhận thông báo hủy nhưng vẫn thử gọi `issue_refund("D1")` bị lỗi rồi mới gọi `finish("cancelled", ...)`, bộ chấm `grade()` nên thưởng `1.0`, `0.7` hay `0.0`? Phân tích tác động của từng lựa chọn lên chính sách học được.

### Tài liệu tham khảo

- [`datawhalechina/how-agentic` — Chương 8: Agentic RL](https://github.com/datawhalechina/how-agentic/blob/main/docs/zh/part02/chapter08.md) (bài toán *Calculator*, *Returns*, *GiGPO*, và *Customer Revision*).
- [`agentscope-ai/Trinity-RFT` v0.6.0](https://github.com/agentscope-ai/Trinity-RFT/tree/v0.6.0) (`trinity/common/config.py`, `trinity/common/workflows/workflow.py`, `trinity/algorithm/advantage_fn/gigpo_advantage.py`, `examples/gigpo_alfworld/gigpo.yaml`).
- [`agentscope-ai/TuFT` v0.2.2](https://github.com/agentscope-ai/TuFT/tree/v0.2.2) (`src/tuft/config.py`, `config/tuft_config.example.yaml`).
- Shao et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (GRPO), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- Feng et al. (2025), *Group-in-Group Policy Optimization for LLM Agent Training* (GiGPO), [arXiv:2505.10978](https://arxiv.org/abs/2505.10978).
- Yao et al. (2024), *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains*, [arXiv:2406.12045](https://arxiv.org/abs/2406.12045).
- Tiếp theo: **Chương 9 — Embodied Agent** (*Tiệm Ăn Robot 2D*, `SteeringMiddleware`, `PermissionEngine`, `RealtimeAgent`).
