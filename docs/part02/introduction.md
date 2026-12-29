# Phần 2 — Chuyên đề Thiết kế & Production (AgentScope Open Stack)

> **Chuyển tiếp từ Phần 1:** Sau 4 chương đầu ([Ch 1](../part01/chapter01.md) → [Ch 4](../part01/chapter04.md)), bạn đã dựng được một *Travel Assistant* v4 có đủ vòng lặp `Agent`, Harness (`ToolBase`, `MCPClient`, `Skill`, `PermissionEngine`), quản trị ngữ cảnh (`ContextConfig`, `Offloader`, Prefix Cache), RAG cục bộ (`ZvecStore`) và ký ức xuyên phiên.

Ở Phần 1, câu hỏi trung tâm là: **“Làm sao lắp ghép thành một Agent chạy đúng và có thể kiểm tra được?”**  
Bước sang **Phần 2**, câu hỏi chuyển sang tầng sâu hơn — vừa ở góc nhìn **nghiên cứu bản chất**, vừa ở góc nhìn **hệ thống production**:

> *Thiết kế nào thực sự làm thay đổi năng lực của Agent, nó hoạt động dưới điều kiện nào, đánh đổi chi phí ra sao, và làm sao chứng minh bằng thực nghiệm thật?*

Ví dụ: lưu thêm lịch sử hội thoại không khó; nhưng khi lịch sử kéo dài qua nhiều tuần, chỉ tìm theo độ tương đồng embedding sẽ dễ lấy nhầm yêu cầu đã bị thay thế, hoặc bỏ sót bản ghi bổ sung trễ theo trục thời gian. Đưa thêm thời gian hai chiều (`valid_from` / `received_on`) và liên kết thực thể giải quyết được lỗi đó — nhưng lại kéo theo bài toán chi phí bảo trì chỉ mục và xung đột khi ghi đồng thời. Chính những bài toán kỹ thuật thật như vậy là trọng tâm của Phần 2.

---

## Bản đồ 6 chuyên đề & AgentScope Open Stack

Khác với Phần 1 đi tuần tự trên một dự án duy nhất, **6 chương của Phần 2 là 6 chuyên đề độc lập**. Bạn có thể đọc theo thứ tự hoặc nhảy thẳng vào chủ đề mình cần, rồi quay lại tra cứu chéo bất cứ lúc nào.

```mermaid
flowchart TB
    CORE["Nền tảng Phần 1\nagentscope==2.0.13\nAgent · Toolkit · ContextConfig · ZvecStore"]
    CORE --> C5["Ch 5: Ký ức của Agent\nReMe (reme-ai) · OpenJudge · TuFT ref"]
    CORE --> C6["Ch 6: Cộng tác Đa Agent\nTeamPipeline · SOPEngine · A2AAgent · AgentTeams"]
    CORE --> C7["Ch 7: Agent Tự tiến hóa\nSkill hot-reload · ReMe · OpenJudge"]
    CORE --> C8["Ch 8: Agentic RL\nRollouts · OpenJudge Reward · GRPO/GiGPO · Trinity-RFT"]
    CORE --> C9["Ch 9: Embodied Agent\nSteeringMiddleware · PermissionEngine · Sim 2D"]
    CORE --> C10["Ch 10: Agent Infra\nBubblewrapWorkspace · SQLite Checkpoint · FastAPI"]
```

| Chương | Câu hỏi cốt lõi | Trụ cột AgentScope 2.0.13 + Open Stack | Bài lab chạy thật trên máy cá nhân |
| --- | --- | --- | --- |
| **[Ch 5: Ký ức của Agent](chapter05.md)** | Khi lịch sử dài và sở thích thay đổi theo thời gian, Agent lưu – cập nhật – đọc lại – tự chấm điểm như thế nào? | **`ReMe`** (`reme-ai`, `ReMeMiddleware`), **`OpenJudge`** (`py-openjudge`), mẫu cấu hình **`TuFT`** | Trợ lý *Feya* + hội thoại đa phiên tiếng Việt kiểu LoCoMo + 4 chiến lược (temporal, A-MEM, summary-readback, profile) + chấm điểm OpenJudge |
| **[Ch 6: Cộng tác Đa Agent](chapter06.md)** | Khi một Agent không đủ, điều phối vai trò, cô lập ngữ cảnh sub-agent, bàn giao và phản biện ra sao? | `TeamPipeline`, `GoalPipeline`, `SOPEngine`, `A2AAgent`, **`OpenJudge`**, kiến trúc **`AgentTeams`** | *Tech Editorial & Code Studio* (đa vai trò chạy 100% bằng DeepSeek) |
| **[Ch 7: Agent Tự tiến hóa](chapter07.md)** | Làm sao biến kinh nghiệm thất bại/thành công thành kỹ năng tái sử dụng mà không rơi vào thoái hóa? | Hot-reload `Skill` (`SKILL.md`), **`ReMe`**, **`OpenJudge`**, `TracingMiddleware` | Môi trường *Thị trấn Đèn Lồng (Mini Town)* + tuyển chọn phiên bản bằng OpenJudge |
| **[Ch 8: Agentic RL](chapter08.md)** | Vì sao cần RL đa lượt cho Agent, và GRPO khác GiGPO ở khâu gán công (credit assignment) thế nào? | **`Trinity-RFT`** (Explorer–Buffer–Trainer), **`OpenJudge`** reward, **`TuFT`** | Môi trường *Calculator* & *E-commerce Returns* + kiểm chứng advantage GRPO vs GiGPO từ rollout thật + validator YAML |
| **[Ch 9: Embodied Agent](chapter09.md)** | Vòng lặp đóng trong môi trường vật lý có nhiễu đòi hỏi can thiệp và chốt an toàn gì? | `Agent` + `SOP` + `SteeringMiddleware` + `PermissionEngine` + MCP + `RealtimeAgent` | *Tiệm Ăn Robot 2D (Tabletop Kitchen Sim)* bằng Python thuần |
| **[Ch 10: Agent Infra](chapter10.md)** | Đưa Agent ra production cần cô lập sandbox, bền vững checkpoint, đồng thời và quản trị ngân sách ra sao? | `BubblewrapWorkspace` (`/usr/bin/bwrap`), `storage-sql` (`AgentState`), `TaskCreate`/`TaskUpdate`, FastAPI `create_app` | *Agent Workbench* chạy thật trên Linux không cần Docker |

> **Phân biệt module chạy thật cục bộ vs tham chiếu kiến trúc/stub:** Các bài lab ở cột ngoài cùng bên phải chạy trực tiếp trên máy cá nhân (CPU/Linux + API DeepSeek). Một số thành phần nâng cao được trình bày ở mức **kiến trúc tham chiếu, stub hoặc cấu hình kiểm chứng schema** thay vì chạy full production cục bộ: `GoalPipeline`, `A2AAgent`, `AgentTeams` (Ch 6), luồng audio đầy đủ của `RealtimeAgent` (Ch 9), và vòng lặp huấn luyện GPU của **`Trinity-RFT`** / **`TuFT`** (Ch 5, Ch 8 — máy 8 GB VRAM chỉ chạy env CPU, validator YAML và kiểm thử advantage).

---

## Cách học hiệu quả ở Phần 2

Với mỗi chương, hãy luôn soi qua **4 câu hỏi**:

1. **Cơ chế này thay đổi lớp nào của hệ thống?** (Đầu vào ngữ cảnh, cấu trúc lưu trữ, chính sách điều phối, hàm thưởng hay trọng số mô hình?)
2. **Vì sao nó có thể hiệu quả?** (Vấn đề gốc ở `how-agentic` nào đang được giải quyết?)
3. **Điều kiện cần để nó không phản tác dụng là gì?** (Ví dụ: bitemporal query chỉ đúng nếu chọn `valid_from` mới nhất thay vì `received_on` mới nhất; A-MEM graph expansion chỉ tốt nếu không làm tràn ngân sách ngữ cảnh.)
4. **Thực nghiệm đã kiểm chứng mắt xích nào — và *chưa* kiểm chứng mắt xích nào?**

Quy ước **3 tầng thực nghiệm** kế thừa từ `how-agentic`:

- **Thí nghiệm cơ chế (Mechanism Lab):** Dữ liệu nhỏ, sạch, cô lập đúng 1 biến (thường chạy hoàn toàn offline trong `test_chNN_offline.py` với 0 token LLM).
- **Tái hiện thu nhỏ (Scaled Reproduction):** Giữ nguyên luồng cốt lõi của phương pháp gốc nhưng thu gọn kích thước dữ liệu hoặc dùng API nhẹ (`DEEPSEEK_API_KEY` + `LocalEmbeddingModel` CPU/ONNX) để chạy pass ngay trên laptop/workstation RTX 3070 8 GB không cần Docker hay GPU cluster.
- **Tham chiếu Production / Cluster (Reference Config):** Với các khâu đòi hỏi GPU lớn (như fine-tuning LoRA 4B bằng **`TuFT`** ở Ch 5 hay huấn luyện RL bằng **`Trinity-RFT`** ở Ch 8), giáo trình cung cấp **cấu hình YAML chuẩn upstream đã được kiểm tra schema** kèm phân tích kỹ khi nào thực sự đáng bỏ chi phí huấn luyện.

---

## Nguyên tắc đọc kết quả thực nghiệm

> Mọi con số trace, điểm **`OpenJudge`**, tỷ lệ token và độ trễ trong Phần 2 đều được **thu trực tiếp từ lần chạy kiểm thử thật** trên `.venv` hiện tại (`Python 3.12`, `agentscope==2.0.13`, `deepseek-chat`).

Chúng tôi luôn tách rõ hai loại thông tin: **báo cáo từ bài báo/tài liệu gốc** (để hiểu bối cảnh học thuật) và **kết quả đo thực tế trên máy này** (kèm điều kiện dữ liệu, model, nhiệt độ, và cả những trường hợp chưa cải thiện hoặc lỗi thực tế nếu có).

Hãy bắt đầu hành trình chuyên sâu với **[Chương 5 — Ký ức của Agent](chapter05.md)**.
