---
type: raw
status: active
topic: "GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models"
date: 2026-12-27
tags:
  - survey
  - raw-source
  - glm-4-5
  - moe
  - llm-architecture
  - post-training
  - agentic-rl
---
# Survey: GLM-4.5 — Kiến trúc, Huấn luyện & Hạ tầng RL cho Mô hình Nền tảng Hợp nhất (ARC)

## 1. Problem Formulation & Motivation

### Bức tranh tổng & Nút thắt cốt lõi
Trước thế hệ mô hình cuối 2025, các hệ thống LLM lớn thường rơi vào tình trạng **"chia nhà để ở"**: một mô hình chuyên suy luận sâu (*thinking model* — nghĩ rất lâu nhưng chậm chạp khi hỏi chuyện thường), một mô hình chuyên trò chuyện trực tiếp (*chat model* — nhanh nhưng hụt hơi trước bài toán nhiều bước), và một quy trình tách biệt để làm tác tử gọi công cụ (*coding/web agent*) [1]. Khi cố gộp cả ba năng lực **Agentic, Reasoning và Coding (ARC)** vào chung một bộ trọng số duy nhất, kỹ sư đụng ngay bốn nút thắt vật lý và toán học:

1. **Nghẽn hiệu suất tham số (Parameter Efficiency Bottleneck):** Với cùng một ngân sách tính toán cho mỗi từ sinh ra (*active parameters*), nên xây mô hình "bè ngang" (rộng, nhiều chuyên gia, ít tầng) hay "vươn cao" (hẹp, nhiều tầng) để tối ưu khả năng suy luận dài hơi [1]?
2. **Xung đột mục tiêu trong huấn luyện (Objective Interference):** Trong kiến trúc Mixture-of-Experts (MoE), luật phạt chia đều tải truyền thống lại kéo tụt chất lượng ngôn ngữ [2]; còn trong học tăng cường (RL), việc vừa muốn mô hình trả lời nhanh, vừa muốn nó suy luận dài tới 64K token dễ làm hai thói quen triệt tiêu lẫn nhau [1].
3. **Sập tín hiệu học trong RL (Zero-Variance Gradient Death & Length Unlearning):** Khi bài tập quá dễ hoặc quá khó, hoặc khi ép độ dài đầu ra ngắn trước khi kéo dài, quá trình RL rơi vào trạng thái đốt GPU nhưng không tạo ra tín hiệu cập nhật có ích [1][7].
4. **Nghẽn hạ tầng ở tác vụ Agent (Straggler GPU Bubble):** Khác với giải toán thuần văn bản, một tác vụ lập trình thực tế phải chạy lệnh trong hộp cát Docker nhiều vòng, thời gian hoàn thành lệch nhau rất mạnh — làm tê liệt toàn bộ cụm GPU nếu dùng kiến trúc RL đồng bộ truyền thống [1][10].

### Phạm vi & Bản đồ tư duy của chương (Scope & Mental Model)
Chương khảo sát này giải phẫu trọn vẹn báo cáo kỹ thuật **GLM-4.5** (`arXiv:2508.06471`, Zhipu AI & Đại học Thanh Hoa, 08/2025) [1] cùng các công trình nền tảng mà nó kế thừa [2]–[11]. Thay vì xem GLM-4.5 như một danh sách thông số rời rạc, hãy hình dung toàn bộ hệ thống như **5 mắt xích liên hoàn**: xây bộ khung sâu–hẹp → nuôi dữ liệu 23 nghìn tỷ token theo lộ trình tăng dần độ khó → rèn 3 chuyên gia riêng biệt → chưng cất về 1 thân máy biết "chuyển số" → vận hành toàn bộ vòng RL trên hạ tầng lai `slime`.

~~~text
[1. KIẾN TRÚC SÂU-HẸP]        [2. PRE & MID-TRAINING 23T]       [3. POST-TRAINING 2 PHA]
  355B Total / 32B Active       4K General (Muon, Cosine)         Stage 1: 3 Experts riêng
  92 Layers, 96 Q-Heads   --->  32K Repo-Code + Diffs       --->   (Reasoning/Agent/Chat)
  160 Experts (Loss-Free)       128K Reasoning + Agents                    |
  + 1 MoE MTP Layer             (Best-fit packing + RoPE 1M)     [4-Stage Rejection Filter]
                                                                           v
[5. HẠ TẦNG RL "SLIME"]                                           Stage 2: Overall SFT 128K
  Sync Colocated (Math RL)  <===================================> Hybrid Model (Thinking ⇄
  Async Disaggregated (Agent SWE Docker + Data Buffer)                          Direct Mode)
~~~

---

## 2. High-Level Taxonomy (Overview Matrix)

Bảng dưới đây đối chiếu 5 trụ cột thiết kế của **GLM-4.5** với cách làm phổ biến trước đó để định vị nhanh từng quyết định kỹ thuật trước khi bóc tách sâu ở Mục 3.

| Trụ cột thiết kế | Cách tiếp cận cũ / phổ biến | Cơ chế cốt lõi của GLM-4.5 | Điều kiện / Giả định vận hành | Đánh đổi chính (Key Trade-off) | Nguồn chính |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hình học MoE & Attention** | Bè ngang, ít tầng (~61 tầng, chiều ẩn 7168, 256–384 experts) | **Sâu & hẹp**: 92 tầng, chiều ẩn 5120, 160 experts, tăng 2.5× số head (96 Q / 8 KV) + **QK-Norm** + **MTP** | Cần GQA (8 KV heads) để kiểm soát bộ nhớ KV-cache khi nhân số Q-heads | Train loss không giảm thêm rõ rệt, nhưng điểm suy luận tăng đều; tăng chiều sâu đòi hỏi ổn định logit chặt (QK-Norm) | [1][3][5][6] |
| **Điều phối MoE (Routing)** | Softmax gate + phạt phụ chia tải (*auxiliary balance loss*) | **Sigmoid gate** + **Loss-Free Balance Routing** (cập nhật `bias` ngoài loss chính) + phạt sequence siêu nhỏ `0.0001` | Đóng băng tốc độ cập nhật `bias` (`0.001 → 0.0`) sau 15T token đầu để hội tụ mượt | Triệt tiêu xung đột gradient chia tải, nhưng cần theo dõi tải cục bộ trong từng câu dài | [1][2][3] |
| **Tối ưu & Dữ liệu 23T** | AdamW + lịch WSD; nhồi chung 1 pha hoặc cắt ngẫu nhiên mọi giai đoạn | **Muon optimizer** + **Cosine decay**; 2 pha Pre-train (`4K`, tắt best-fit) → Mid-train (`32K→128K`, bật best-fit + RoPE `10K→1M`) | Muon cần scale update RMS (`0.2`) và weight decay (`0.1`) khi scale lớn | Hội tụ nhanh, chịu batch lớn (`64M` tokens), tránh underfit của WSD; nhưng quy trình chia pha dữ liệu phức tạp hơn | [1][4][8][9] |
| **Post-Training & RL** | SFT đơn lẻ hoặc RL tăng dần độ dài nhiều nấc (*multi-stage length RL*) | **Expert Model Iteration** → lọc 4 tầng → **Overall SFT Hybrid**; **GRPO bỏ KL**, **Curriculum 2 nấc**, **RL thẳng 64K**, **Token-weighted loss** | Cần nguồn đề verified cực sạch (đặc biệt ở Stage 2 và Science RL) & sandbox thực thi unit test | Giữ trọn năng lực suy luận 64K và gom 2 chế độ Thinking/Direct; nhưng chi phí rollout ở 64K ngay từ đầu rất đắt | [1][7] |
| **Hạ tầng RL (`slime`)** | Một chế độ đồng bộ duy nhất cho mọi tác vụ RL | Kiến trúc lai trên Ray: **Colocated Sync** (Reasoning) + **Disaggregated Async** (Agentic SWE) nối qua **Data Buffer** | Cần hệ thống Docker đồng thời mật độ cao và API HTTP thống nhất cho nhiều agent framework | Xóa sổ bong bóng GPU chờ ở tác vụ Agent; đổi lại phải quản lý đồng bộ trọng số định kỳ (*off-policy gap*) | [1][10] |

---

## 3. Deep-Dive into Core Mechanisms

### 3.1 Hình học Sâu–Hẹp, 96 Attention Heads & Loss-Free Routing trong MoE

#### Lớp 1 — Nút thắt & Ẩn dụ lõi
Hãy hình dung bạn xây một **bệnh viện có 160 bác sĩ chuyên khoa** (`experts`), mỗi khi một bệnh nhân (`token`) bước vào, nhân viên điều phối ở cổng (`router`) chỉ gọi đúng **8 bác sĩ phù hợp nhất** cộng thêm **1 bác sĩ tổng quát trực cố định** (`shared expert`) [1]. Nhờ vậy, bệnh viện có kiến thức đồ sộ của 355 tỷ tham số nhưng chi phí xử lý mỗi từ chỉ tương đương 32 tỷ tham số [1].

Khi thiết kế bệnh viện này, nhóm GLM-4.5 đụng hai câu hỏi hóc búa:
1. **Xây nhà bè ngang hay xây tháp cao?** Thay vì mở rộng chiều ngang mỗi tầng thật lớn và ít tầng (kiểu thiết kế phổ biến ở một số mô hình ~671B hay ~1043B tham số chỉ có khoảng 61 tầng), GLM-4.5 chọn **xây hẹp nhưng cao vút lên 92 tầng** — giống như cho ca bệnh đi qua nhiều vòng hội chẩn nối tiếp nhau hơn để xử lý chuỗi suy luận nhiều bước [1].
2. **Chống nghẽn cổ chai ở bác sĩ nổi tiếng mà không làm bác sĩ chữa tệ đi:** Ở cách làm cũ, cứ bác sĩ nào quá đông khách thì bị trừ điểm vào bảng đánh giá chuyên môn (*auxiliary loss*) [2]. Hệ quả là mô hình bị giằng co giữa "chữa đúng bệnh" và "chia đều khách cho khỏi bị phạt" [2]. GLM-4.5 bỏ cách phạt đó: nhân viên điều phối chỉ cầm thêm một **tờ giấy nháp ghi độ ưu tiên (`bias`)** — ai quá bận thì tạm hạ nhẹ ưu tiên ở lượt sau, ai rảnh thì nhích lên — hoàn toàn **không đụng tới bảng điểm chất lượng ngôn ngữ** [1][2].

#### Lớp 2 — Cơ chế dưới nắp ca-pô & Thông số thực tế
- **Thông số kiến trúc cốt lõi (GLM-4.5 vs. GLM-4.5-Air):**
  - **GLM-4.5:** 355B tổng / 32B kích hoạt; **92 tầng** (3 tầng Dense đầu + 89 tầng MoE) + **1 tầng MoE MTP**; chiều ẩn (`hidden dim`) `5120`; `160` routed experts (top-8) + `1` shared expert; `96` attention heads / `8` KV heads (Grouped-Query Attention, `head dim = 128`, partial RoPE); bật **QK-Norm** [1].
  - **GLM-4.5-Air:** 106B tổng / 12B kích hoạt; **46 tầng** (1 Dense + 45 MoE) + `1` MTP; chiều ẩn `4096`; `128` routed experts (top-8) + `1` shared; `96` Q-heads / `8` KV-heads; không bật QK-Norm [1].
- **Nghịch lý 2.5× Attention Heads & Vai trò của QK-Norm:** GLM-4.5 dùng tới `96` query heads cho chiều ẩn `5120` (gấp 2.5 lần tỷ lệ thông thường) [1]. Thú vị là tăng số head này **không hề làm giảm training loss**, nhưng lại cải thiện ổn định điểm số trên các bài thi suy luận như MMLU và BBH [1]. Khi kết hợp kiến trúc sâu 92 tầng với bộ tối ưu mạnh như Muon, điểm attention (`logits`) dễ vọt biên độ gây vỡ quá trình học — vì vậy GLM-4.5 chuẩn hóa riêng vector Query và Key ngay trước phép nhân attention (**QK-Norm**) để giữ biên độ logit ổn định xuyên suốt quá trình huấn luyện [1][5].
- **Điều phối Sigmoid + Loss-Free Balance:** Thay vì dùng hàm softmax (ép điểm các expert phải triệt tiêu lẫn nhau), GLM-4.5 dùng **sigmoid gate** độc lập cộng với `bias` điều chỉnh động [1][3]. Tốc độ cập nhật `bias` đặt ở `0.001` cho **15T token đầu** và hạ về `0.0` cho phần còn lại để hội tụ hoàn toàn; đồng thời giữ một hệ số phạt cấp độ câu (*sequence-level balance loss*) siêu nhỏ `0.0001` làm van an toàn chống tình trạng một câu dài dồn cực đoan vào vài expert [1].
- **Tầng MTP (Multi-Token Prediction):** Gắn thêm 1 tầng MoE chuyên dự đoán song song các token kế tiếp ngay trong một lần chạy (*forward pass*) với trọng số loss $\lambda = 0.3$ (15T token đầu) rồi giảm xuống $\lambda = 0.1$ [1]. Khi triển khai thực tế, tầng này phục vụ trực tiếp cho cơ chế **speculative decoding** (tự đoán nháp trước nhiều token rồi kiểm tra lại trong một nhịp) giúp tăng mạnh tốc độ sinh mã và gọi công cụ [1][6].

~~~text
  Token x (5120-d)
        |
        v
  [Tầng 1..3: Dense] ---> Gom ngữ cảnh thô ban đầu
        |
        v
  [Tầng 4..92: MoE]
   +-- Self-Attention: GQA (96 Q-heads / 8 KV-heads) + Partial RoPE + QK-Norm
   +-- Router: score_i = sigmoid(W_g * h) + bias_i   (bias chỉnh ngoài loss chính)
   +-- Kích hoạt: Top-8 Experts (trong 160) + 1 Shared Expert  (~32B active)
        |
        v
  [+1 MoE MTP Layer] ---> Dự đoán nhiều token song song (Speculative Decoding)
~~~

#### Lớp 3 — Điểm mạnh, Điểm mù & Câu hỏi mồi Socratic
- **Điểm mạnh:** Nằm trên đường biên hiệu quả (*Pareto frontier*) về hiệu năng trên mỗi tỷ tham số — chỉ nặng bằng khoảng một nửa đến một phần ba nhiều đối thủ mở nhưng bám sát hoặc vượt trên nhóm bài thi ARC [1].
- **Điểm mù:** Phát hiện "96 heads không giảm training loss nhưng tăng điểm suy luận" hiện vẫn là quan sát thực nghiệm; báo cáo chưa đưa ra giải thích lý thuyết nhân quả chặt chẽ về lý do hiện tượng này xảy ra [1].

> **Dừng 3 giây nghĩ thử:**  
> Nếu bạn đang là kỹ sư thiết kế kiến trúc và chỉ nhìn vào duy nhất đường cong *training loss* để quyết định có nên tăng gấp 2.5 lần số attention head hay không, bạn sẽ đưa ra quyết định gì — và bài học rút ra cho việc đánh giá kiến trúc LLM là gì?  
> *(Gợi ý tự kiểm chứng: Bạn sẽ gạt phăng ý tưởng 96 heads vì tưởng vô ích! Loss dự đoán từ kế tiếp không phải lúc nào cũng phản ánh đủ năng lực suy luận nhiều bước ở bài thi thực tế.)*

---

### 3.2 Lộ trình Dữ liệu 23T Token (Pre-Training → Mid-Training) & Muon Optimizer

#### Lớp 1 — Nút thắt & Ẩn dụ lõi
Bạn không thể đào tạo một kỹ sư phần mềm giỏi bằng cách ngày đầu tiên đã ném cho họ đọc nguyên một kho mã nguồn dài 100.000 từ. Ngược lại, nếu chỉ cho họ đọc mãi các đoạn văn ngắn 4.000 từ thì khi gặp một dự án lớn nhiều file liên kết nhau, họ sẽ mù hoàn toàn bối cảnh [1].

GLM-4.5 giải quyết bằng chiến lược **"học phổ thông trước, chuyển cấp chuyên sâu sau"** trên tổng cộng **23 nghìn tỷ token**:
- **Pre-training (Khung nhìn 4K):** Đọc rộng web, sách, báo, code — nhưng biết **đọc kỹ lại phần tinh hoa** (tầng web chất lượng cao nhất được học lặp lại hơn 3.2 vòng) và dùng bộ lọc ngữ nghĩa để vứt bỏ các trang web sinh hàng loạt từ khuôn mẫu (*template*) [1][8].
- **Mid-training (Mở tầm mắt 4K → 32K → 128K):** Bắt đầu nạp dữ liệu đúng mùi đời thực: ghép trọn các file code cùng một kho GitHub kèm Pull Request dạng `diff`, nạp chuỗi suy luận toán/khoa học tổng hợp và chuỗi hành động của Agent [1].

Một chi tiết cực kỳ tinh tế về cách "đóng gói sách" (**Best-Fit Packing**):
- Ở giai đoạn học phổ thông (`4K`), việc **cắt ngẫu nhiên** văn bản lại là điều tốt (như bài tập luyện đoán tình huống thiếu đầu thiếu đuôi — *data augmentation*) [1].
- Nhưng sang giai đoạn chuyên sâu (`32K–128K`), cắt ngang một bài giải toán hay một chuỗi sửa lỗi liên file sẽ **đánh gãy hoàn toàn mạch logic** — lúc này GLM-4.5 mới bật chế độ sắp xếp khít (*best-fit packing*) để giữ nguyên vẹn từng tài liệu [1][9].

#### Lớp 2 — Cơ chế dưới nắp ca-pô & Muon Optimizer
- **Lọc dữ liệu đa tầng:**
  - *Web & Multilingual:* Chia bucket theo điểm chất lượng (lấy cảm hứng từ Nemotron-CC), loại bucket thấp nhất, up-sample bucket cao nhất (> 3.2 epochs); chạy thêm **SemDeDup** bằng embedding vì bộ lọc truyền thống MinHash bỏ lọt các trang sinh từ template có câu chữ hơi khác nhau nhưng ý nghĩa lặp lại [1][8].
  - *Code:* Lọc theo luật + phân 3 hạng chất lượng bằng mô hình chuyên biệt theo ngôn ngữ; áp dụng mục tiêu **Fill-In-the-Middle (FIM)** (điền đoạn code khuyết ở giữa) cho toàn bộ mã nguồn; với trang web chứa code thì dùng bộ tách cấu trúc riêng để không làm hỏng định dạng [1].
  - *Math & Science:* Dùng LLM lớn chấm điểm tỷ lệ nội dung giáo dục rồi huấn luyện bộ phân loại nhỏ để quét toàn bộ kho dữ liệu và tăng tỷ trọng tài liệu điểm cao [1].
- **3 chặng Mid-training nối tiếp:** (1) *Repo-level Code* (`4K → 32K`, nối các file cùng repo + issue/PR/commit dạng diff); (2) *Synthetic Reasoning* (tổng hợp quá trình suy luận toán, khoa học, lập trình thi đấu); (3) *Long-context & Agent* (`32K → 128K`, kéo tần số cơ sở của RoPE từ `10,000` lên `1,000,000` để mô hình nhận diện vị trí ở khoảng cách xa + nạp lượng lớn trajectory agent tổng hợp) [1].
- **Tại sao chọn Muon Optimizer & Cosine Decay thay vì AdamW & WSD?**
  - Hãy hình dung bề mặt tối ưu như một hẻm núi dài và hẹp: bộ tối ưu thường dễ bị lắc qua lắc lại hai bên vách núi. **Muon** lấy ma trận động lượng (*momentum*, $\mu = 0.95$) của các lớp trọng số 2 chiều rồi chạy **5 vòng lặp Newton-Schulz** để "trực giao hóa" (*orthogonalize*) bước cập nhật — hiểu nôm na là làm phẳng sự lệch tỷ lệ giữa các hướng, giúp mỗi bước đi đều chắc chắn và chịu được kích thước lô (*batch size*) rất lớn [1][4].
  - GLM-4.5 áp dụng Muon cho toàn bộ trọng số ma trận ẩn (trừ embedding, bias và RMSNorm), chỉnh `update RMS = 0.2`, `weight decay = 0.1`, không dùng dropout, tăng dần batch size từ `16M → 64M` token trong 500B token đầu [1].
  - Về lịch giảm tốc độ học (`learning rate`), nhóm chọn **Cosine decay** (`2.5e-4 → 2.5e-5`) thay vì Warmup-Stable-Decay (WSD), vì thí nghiệm sớm cho thấy giai đoạn phẳng (*stable*) của WSD gây **học chưa tới (underfitting)** trên các bài đo kiến thức như SimpleQA và MMLU [1].

~~~text
  [PRE-TRAINING: 4K ctx]          [MID-TRAINING 1: 32K]         [MID-TRAINING 2: 128K]
  Web (SemDeDup, >3.2 ep)   --->  Repo Code (Cross-file)  --->  Long Docs + Agent Traces
  Code (3-tier + FIM)             GitHub Issues/PRs/Diff        Synthetic Reasoning
  Random Truncation (NO pack)     Best-Fit Packing ON           Best-Fit Packing ON
  RoPE base = 10,000              RoPE base = 1,000,000         Batch = 64M, Muon + Cosine
~~~

#### Lớp 3 — Điểm mạnh, Điểm mù & Câu hỏi mồi Socratic
- **Điểm mạnh:** Tách bạch pha Mid-training giúp bơm mạnh kỹ năng lập trình cấp dự án (repo-level) và agent mà không làm loãng nền tảng tri thức chung ở pha Pre-training [1].
- **Điểm mù:** Việc phụ thuộc nhiều vào dữ liệu suy luận tổng hợp (*synthetic reasoning*) và chuỗi agent tổng hợp đặt ra rủi ro trần chất lượng bị giới hạn bởi năng lực của mô hình sinh dữ liệu [1].

> **Dừng 3 giây nghĩ thử:**  
> Tại sao khi mở độ dài ngữ cảnh từ 4K lên 32K, kỹ sư không chỉ đơn giản là "cho model đọc văn bản dài hơn" mà phải sửa cả tần số cơ sở của RoPE từ `10,000` lên `1,000,000`?  
> *(Tự kiểm tra: RoPE giống như kim đồng hồ đánh dấu vị trí từng từ. Nếu đồng hồ quay quá nhanh — chu kỳ ngắn `10,000` — thì đến vị trí thứ 30.000, các kim quay vòng lặp loạn lên khiến model không phân biệt được xa–gần nữa; giãn chu kỳ lên `1,000,000` giúp "thước đo" đủ dài cho 128K token.)*

---

### 3.3 Post-Training 2 Pha: Expert Model Iteration & Tư duy Lai (Hybrid Reasoning)

#### Lớp 1 — Nút thắt & Ẩn dụ lõi
Nếu bạn cố dạy **cùng một học viên** vừa biết giải toán Olympic kéo dài 20 trang nháp, vừa biết viết code sửa repo qua dòng lệnh, lại vừa biết trả lời câu *"Hôm nay trời đẹp nhỉ"* trong 1 giây bằng một đợt huấn luyện RL gộp chung ngay từ đầu, các kỹ năng sẽ dẫm chân lên nhau: model có thể bị "lậm nghĩ lâu" cho cả câu chào hỏi, hoặc mất độ sắc bén ở toán khó [1].

GLM-4.5 giải quyết bằng chiến lược **"huấn luyện 3 đội tuyển chuyên biệt trước, rồi lọc giáo án tinh hoa để chưng cất về 1 người toàn năng"** (*Expert Model Iteration*) [1]:
- **Pha 1 (Expert Training):** Tách ra 3 mô hình chuyên gia riêng: **Reasoning Expert** (Toán/Code/Khoa học), **Agent Expert** (Tìm kiếm web/Sửa phần mềm/Gọi công cụ), và **General Chat Expert** (Giao tiếp tổng quát) [1]. Mỗi chuyên gia đều được "làm nóng" nhẹ bằng SFT (*Cold Start SFT*) rồi đẩy hết công suất bằng RL chuyên biệt [1].
- **Pha 2 (Unified Training):** Cho 3 chuyên gia giải hàng triệu bài mẫu, đưa qua **bộ lọc loại thải 4 tầng** (*Rejection Sampling*), rồi dùng chính tập mẫu tinh khiết đó huấn luyện lại mô hình gốc (*Overall SFT* ở ngữ cảnh `128K`) [1]. Bằng cách cân đối chủ đích tỷ lệ bài có chuỗi suy nghĩ dài (*full CoT*) và bài trả lời trực tiếp (*direct*), một bộ trọng số duy nhất học được cách tự bật/tắt giữa **Thinking Mode** và **Direct Mode** [1].

#### Lớp 2 — Cơ chế dưới nắp ca-pô: Bộ lọc 4 tầng & Tự chưng cất lặp
- **4 cửa kiểm duyệt trong Rejection Sampling (trước khi chưng cất):**
  1. *Hình thức & Độ sạch:* Loại bỏ mẫu lặp vòng vô tận, quá ngắn, bị cắt cụt, hoặc sai cấu trúc khung suy luận [1].
  2. *Kiểm chứng đúng/sai khách quan:* Với toán/code/khoa học có đáp án chuẩn, chỉ giữ lại bài cho kết quả đúng [1].
  3. *Chấm điểm bằng Reward Model:* Với câu hỏi mở/chủ quan (viết lách, hội thoại), dùng mô hình chấm điểm để lọc bản tốt nhất [1].
  4. *Kiểm chứng giao thức công cụ:* Với kịch bản Agent, bắt buộc đúng cú pháp gọi tool **và** chuỗi hành động phải đi tới trạng thái đích mong muốn (*terminal state*) [1].
- **Tự chưng cất lặp trong Agentic RL (*Iterative Self-Distillation*):** Vì chạy RL cho Agent rất tốn thời gian và dễ chạm trần sớm, nhóm không chạy RL một lèo. Khi RL bắt đầu chững lại, họ lấy chính các lời giải xuất sắc do bản RL vừa tạo ra để thay thế dữ liệu SFT khởi đầu (*Cold Start*), tạo ra một điểm xuất phát mạnh hơn, rồi **lại chạy tiếp vòng RL khó hơn** trên bản mới đó [1].

~~~text
                +---> [Reasoning Expert] (Cold SFT -> 64K RL) ----+
                |                                                  |
[Base Model] ---+---> [Agent Expert]     (Cold SFT -> Async RL) ---+--> [4-Stage Rejection Filter]
                |                                                  |     (Format/Verify/RM/ToolEnd)
                +---> [General Expert]   (Cold SFT -> General RL) -+               |
                                                                                   v
                                                      [Overall SFT 128K: Trộn full-CoT + Direct]
                                                                                   |
                                                                                   v
                                                       [GLM-4.5 Unified: Thinking ⇄ Direct Mode]
~~~

#### Lớp 3 — Điểm mạnh, Điểm mù & Câu hỏi mồi Socratic
- **Điểm mạnh:** Chia để trị giúp tối ưu từng miền năng lực đến sát trần mà không bị nhiễu chéo, đồng thời mở khóa chế độ suy luận lai linh hoạt cho người dùng cuối [1].
- **Điểm mù:** Chất lượng mô hình hợp nhất phụ thuộc sống còn vào tỷ lệ pha trộn giữa mẫu Thinking và Direct cùng độ chặt của bộ lọc 4 tầng; nếu lọc quá gắt có thể làm giảm đa dạng phong cách, còn lọc lỏng sẽ kéo lỗi từ một chuyên gia lây sang toàn hệ thống [1].

> **Dừng 3 giây nghĩ thử:**  
> Ở cửa kiểm duyệt thứ 4 dành cho Agent, giả sử bạn chỉ kiểm tra xem mô hình có gọi đúng cú pháp JSON của công cụ hay không, mà *quên* kiểm tra xem chuỗi hành động đó có thực sự giải xong việc ở bước cuối hay không. Khi gộp vào model cuối, người dùng sẽ gặp kiểu lỗi khó chịu nào?  
> *(Tự kiểm tra: Model sẽ trở thành một "nhân viên làm màu" — bấm gọi tool rất đúng chuẩn cú pháp, chạy loanh quanh vài bước rồi... bỏ dở giữa chừng mà vẫn tự tin chốt câu trả lời!)*

---

### 3.4 Động cơ Học Tăng Cường: Reasoning RL, Agentic RL & General RL

#### Lớp 1 — Nút thắt & Ẩn dụ lõi
Trái tim của giai đoạn RL trong GLM-4.5 là thuật toán **GRPO** (*Group Relative Policy Optimization* — loại bỏ thành phần phạt KL) [1][7]. Để hiểu nhanh GRPO mà không bị ngợp ký hiệu, hãy hình dung cơ chế **chấm điểm theo đường cong trong một lớp học** (*grading on a curve*):
- Với mỗi bài toán, mô hình tự giải thử $K$ cách khác nhau. Cách nào đạt điểm cao hơn mức trung bình của chính $K$ lần thử đó thì được thưởng (tăng xác suất lặp lại), cách nào thấp hơn trung bình thì bị phạt [1][7].

Từ cơ chế tưởng chừng đơn giản này, GLM-4.5 phát hiện **4 cái bẫy thực chiến** rất dễ làm chết quá trình huấn luyện:
1. **Bẫy "cả lớp cùng 0 điểm hoặc cùng 10 điểm" (Zero-Variance):** Đề quá khó khiến cả $K$ lần thử đều sai (toàn `0`), hoặc khi model giỏi lên thì đề cũ quá dễ khiến cả $K$ lần đều đúng (toàn `1`). Lúc này không có ai hơn ai, độ lệch bằng `0` → **đốt GPU nhưng model không học được chữ nào** [1]. *Cách gỡ:* Giáo trình tăng độ khó 2 giai đoạn (*2-Stage Difficulty Curriculum*), và giai đoạn 2 chỉ dùng nguồn đề có đáp án xác thực tuyệt đối [1].
2. **Bẫy "ép vận động viên marathon chạy nước rút" (Length Unlearning):** Sau khi SFT đã luyện cho model quen sức bền suy luận tới `64K` token, nhiều người nghĩ nên chạy RL ở độ dài ngắn trước cho đỡ tốn GPU rồi mới mở lên `64K`. GLM-4.5 chứng minh làm vậy sẽ khiến model **quên vĩnh viễn cách nghĩ sâu**, độ dài đầu ra tụt mạnh và không hồi phục nổi ở giai đoạn sau [1]. *Cách gỡ:* Chạy thẳng RL 1 giai đoạn ở trọn mức `64K` ngay từ đầu [1].
3. **Bẫy "lách luật viết code cụt" (Length Bias trong Code RL):** Nếu tính điểm phạt/thưởng trung bình theo từng bài (*sequence-mean*), model có xu hướng chuộng sinh các đoạn code ngắn, lặp đi lặp lại kiểu "ăn chắc mặc bền" [1]. *Cách gỡ:* Đổi sang tính loss có trọng số theo từng token (*token-weighted mean loss*) giúp hội tụ nhanh hơn hẳn và triệt tiêu thiên lệch độ dài [1].
4. **Bẫy "nói hay nhưng bấm sai nút" trong Agentic RL:** Khi làm agent tìm web hay sửa mã nguồn (SWE), nếu model sai định dạng gọi công cụ giữa chừng thì không nên cho chạy tiếp lãng phí môi trường — GLM-4.5 áp **luật phạt định dạng theo quy trình** (*Process Action Format Penalty*): sai cú pháp là **dừng ngay và nhận 0 điểm** [1].

#### Lớp 2 — Công thức hình thức (kèm dịch nghĩa) & Chi tiết 3 nhánh RL
Với mỗi bài toán $x$, mô hình lấy mẫu $K$ chuỗi hành động/lời giải $\{y_1, \dots, y_K\}$ từ chính sách cũ $\pi_{\text{old}}$ và tối ưu mục tiêu nhóm (bỏ KL loss; với Agent chỉ tính loss trên token do model sinh ra, bỏ qua phản hồi từ môi trường) [1]:

$$L_{\text{RL}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}} \left[ \frac{1}{K} \sum_{i=1}^{K} \left( r(x, y_i) - \bar{r}(x) \right) \right], \qquad \bar{r}(x) = \frac{1}{K} \sum_{i=1}^{K} r(x, y_i)$$

*Đọc công thức theo tiếng Việt đời thường:* $r(x, y_i)$ là điểm của lời giải thứ $i$, còn $\bar{r}(x)$ là điểm trung bình của cả nhóm $K$ lời giải. Hiệu số $r(x, y_i) - \bar{r}(x)$ chính là phần "hơn/kém mặt bằng chung" — nên hễ mọi $r(x, y_i)$ đều bằng `0` hoặc đều bằng `1` thì hiệu số này triệt tiêu về `0` ngay lập tức [1].

Đối với **End-to-End Multi-Turn Function Calling RL** (tương tác đa lượt với môi trường công cụ/MCP server và người dùng giả lập bằng LLM), hàm thưởng mang tính tuyệt đối (*all-or-nothing*) [1]:

$$\text{Reward} = \begin{cases} 1, & \text{nếu } \texttt{FormatCorrect}(a_1, \dots, a_T) \ \text{và} \ \texttt{TaskCompleted}(I, o_0, a_1, o_1, \dots, a_T, o_T) \\ 0, & \text{ngược lại} \end{cases}$$

*Đọc nhanh:* Chỉ được `1` điểm khi **vừa đúng cú pháp ở mọi bước gọi công cụ $a_1 \dots a_T$, vừa hoàn thành trọn vẹn nhiệm vụ cuối cùng**; trượt một trong hai là về `0` [1].

- **Science RL:** Thử nghiệm trên GPQA-Diamond cho thấy ngay cả với định dạng trắc nghiệm đơn giản, chỉ dùng câu hỏi được **chuyên gia xác thực hoàn toàn** cho kết quả vượt trội so với trộn dữ liệu tạp/chưa kiểm chứng [1].
- **General RL (Chống "lách luật kiếm điểm" — Reward Hacking):** Kết hợp 3 nguồn phản hồi cùng lúc: quy tắc xác định tự động (*rule-based*), đánh giá con người (RLHF), và mô hình chấm/phê bình (RLAIF + critique model) giúp cải thiện khả năng tuân thủ chỉ dẫn ổn định mà không bị reward hacking [1].

#### Lớp 3 — Điểm mạnh, Điểm mù & Câu hỏi mồi Socratic
- **Điểm mạnh:** Tận dụng tối đa các môi trường có tín hiệu kiểm chứng tự động (unit test trong hộp cát SWE, kết quả toán, đáp án tìm kiếm web) để nhân rộng RL mà không bị nghẽn bởi nhân công gán nhãn [1].
- **Điểm mù (Cực kỳ đáng lưu ý):** Trong chính Section 3.2, tác giả minh bạch ghi chú rằng **các đường cong thí nghiệm so sánh (ablation)** cho 2-stage curriculum, Single-Stage 64K và Code/Science RL được đo trên **một mô hình thí nghiệm nhỏ hơn**, không chạy lại ablation đầy đủ trên bản 355B do chi phí khổng lồ [1].

> **Dừng 3 giây nghĩ thử:**  
> Tại sao trong công thức Agentic RL ở trên, nhóm GLM-4.5 lại nhấn mạnh phải **che đi (mask out) các token phản hồi từ môi trường** (như log lỗi terminal hay kết quả trang web trả về) khi tính loss cập nhật trọng số?  
> *(Tự kiểm tra: Vì model không kiểm soát được môi trường trả về chữ gì! Nếu tính loss lên cả output của terminal hay trang web, model sẽ bị phạt oan hoặc bị ép học thuộc lòng log lỗi thay vì tập trung tối ưu quyết định hành động của chính nó.)*

---

### 3.5 Hạ tầng RL `slime`: Kiến trúc Lai Đồng Bộ & Bất Đồng Bộ

#### Lớp 1 — Nút thắt & Ẩn dụ lõi
Hãy tưởng tượng bạn vận hành hai kiểu xưởng khác nhau trên cùng một đội thợ (cụm GPU):
- **Xưởng 1 — Giải toán (Reasoning RL):** Mỗi bài giải tốn thời gian gần bằng nhau (xấp xỉ 4–5 nhịp). Cho cả đội làm xong đợt này rồi cùng họp rút kinh nghiệm (cập nhật trọng số) ngay tại chỗ là tiết kiệm nhất — không ai phải đợi ai lâu [1].
- **Xưởng 2 — Sửa phần mềm thực tế (Agentic SWE trong Docker):** Có ca chỉ sửa 1 dòng code mất 30 giây, nhưng có ca phải chạy build lại cả repo trong Docker, thử sai 15 vòng mất tới 15 phút [1]. Nếu bắt cả xưởng **ngồi khoanh tay đợi chiếc xe sửa lâu nhất xong rồi mới cùng rút kinh nghiệm**, hơn nửa số GPU đắt đỏ sẽ cháy tiền để... ngồi chơi (hiện tượng *straggler idle bubble*) [1].

Vì thế Zhipu AI xây dựng và mở nguồn **`slime`** — một hạ tầng RL hợp nhất hỗ trợ linh hoạt **cả hai chế độ vận hành** trên cùng một nền tảng [1][10].

#### Lớp 2 — Cơ chế dưới nắp ca-pô & Sơ đồ luồng song song
`slime` điều phối bằng **Ray** và chia hệ thống thành 3 khối rõ ràng [1][10]:
1. **Rollout Engine (`SGLang` + Router):** Sinh chuỗi suy luận/hành động, gọi hộp cát Docker mật độ cao (cô lập từng tác vụ) và chấm điểm verifier [1].
2. **Data Buffer (Kho đệm trung tâm):** Cầu nối lưu trữ quỹ đạo (dưới dạng chuẩn hóa *message-list* qua một cổng HTTP thống nhất để cắm được nhiều agent framework khác nhau), lọc mẫu và lấy mẫu động (*dynamic sampling*) [1].
3. **Training Engine (`Megatron-LM`):** Rút dữ liệu từ Data Buffer để cập nhật trọng số bằng GRPO, rồi đồng bộ trọng số mới ngược lại cho Rollout Engine [1].

~~~text
  CHẾ ĐỘ 1: COLOCATED SYNCHRONOUS (Dùng cho Math / Reasoning RL — độ dài đều nhau)
  GPU 0..N: [=== Rollout (SGLang) ===][== Train (Megatron) ==][=== Rollout ===]...
            (Chung GPU, chạy nối tiếp, kết hợp dynamic sampling -> tận dụng tối đa GPU)

  CHẾ ĐỘ 2: DISAGGREGATED ASYNCHRONOUS (Dùng cho Agentic SWE — độ dài lệch cực mạnh)
  Rollout GPUs: [Task ngắn][Task ngắn][========= Task Docker dài =========]-->+
                [==== Task vừa ====][Task ngắn][===== Task vừa =====]------->+--> [Data Buffer]
                                                                                     |
  Train GPUs:   [== Train B1 ==][== Train B2 ==][== Train B3 ==] <-------------------+
                        |______________________________________(Sync trọng số định kỳ)
~~~

#### Lớp 3 — Điểm mạnh, Điểm mù & Câu hỏi mồi Socratic
- **Điểm mạnh:** Giải phóng hoàn toàn nút thắt thông lượng cho Agentic RL dài hơi, đồng thời tách rời logic của từng agent framework (qua giao diện HTTP chung) khỏi động cơ huấn luyện Megatron [1][10].
- **Điểm mù:** Trong chế độ bất đồng bộ, khi Rollout GPUs sinh dữ liệu liên tục trong lúc Train GPUs đang cập nhật trọng số, các mẫu nạp vào kho đệm có thể hơi "cũ" so với bộ trọng số mới nhất (*off-policy staleness*) — đòi hỏi kiểm soát chu kỳ đồng bộ trọng số khéo léo để RL không bị mất ổn định [1].

---

## 4. Empirical Findings, Trade-offs & Boundary Conditions

### Kết quả thực nghiệm đã kiểm chứng (12 ARC Benchmarks & CC-Bench)
Trên bộ 12 benchmark ARC (đánh giá tại thời điểm 28/07/2025), **GLM-4.5 xếp hạng 3 toàn cục** (và **hạng 2 về năng lực Agent**, chỉ sau OpenAI o3), còn bản gọn **GLM-4.5-Air (106B/12B)** xếp hạng 6 toàn cục và nằm trên đường biên Pareto về hiệu năng theo số tham số [1].

| Nhóm năng lực | Benchmark | GLM-4.5 (355B/32B) | GLM-4.5-Air (106B/12B) | Đối chứng nổi bật trong paper [1] |
| :--- | :--- | :---: | :---: | :--- |
| **Agentic** | **TAU-Retail / TAU-Airline** | **79.7 / 60.4** *(70.1 TB)* | 77.9 / 60.8 | Claude Sonnet 4: 80.5 / 60.0; Gemini 2.5 Pro: 77.0 / 48.0 [1] |
| **Agentic** | **BFCL V3** (Function Calling) | **77.8** *(Cao nhất)* | 76.4 | Claude Sonnet 4: 75.2; o3: 72.4; Kimi K2: 71.1 [1] |
| **Agentic** | **BrowseComp** (Web Agent) | **26.4** | 21.3 | o3: 49.7; o4-mini: 28.3; Claude Opus 4: 18.8 [1] |
| **Reasoning** | **AIME 24** *(Avg@32)* | **91.0** | 89.4 | o3: 90.3; DeepSeek-R1-0528: 89.3; Gemini 2.5 Pro: 88.7 [1] |
| **Reasoning** | **MATH-500 / GPQA** *(Avg@8)* | **98.2 / 79.1** | 98.1 / 75.0 | o3: 99.2 / 82.7; Claude Opus 4: 98.2 / 79.6 [1] |
| **Reasoning** | **SciCode / LCB / HLE** | **41.7 / 72.9 / 14.4** | 37.3 / 70.7 / 10.6 | o3: 41.0 / 78.4 / 20.0; Claude Opus 4: 39.8 / 63.6 / 11.7 [1] |
| **Coding** | **SWE-bench Verified** *(OpenHands)* | **64.2** | 57.6 | Claude Sonnet 4: 70.4; o3: 69.1; Kimi K2: 65.4; GPT-4.1: 48.6 [1] |
| **Coding** | **Terminal-Bench** *(Terminus)* | **37.5** | 30.0 | Claude Opus 4: 43.2; Claude Sonnet 4: 35.5; o3: 30.2 [1] |
| **General** | **MMLU / SysBench / MultiChallenge** | **90.0 / 81.0 / 52.8** | 87.4 / 77.4 / 42.5 | Claude Sonnet 4: 91.9 / 80.6 / 55.3; DeepSeek-R1-0528: 89.9 / 81.2 / 46.5 [1] |

- **Đánh giá thực chiến có chuyên gia người thật (CC-Bench — 52 tác vụ lập trình trong Claude Code):**
  - GLM-4.5 vs. **Claude Sonnet 4**: `40.4%` thắng / `9.6%` hòa / `50.0%` thua [1].
  - GLM-4.5 vs. **Kimi K2**: `53.9%` thắng / `17.3%` hòa / `28.8%` thua [1].
  - GLM-4.5 vs. **Qwen3-Coder**: `80.8%` thắng / `7.7%` hòa / `11.5%` thua [1].
  - **Độ tin cậy khi gọi công cụ (Tool-Calling Success Rate):** GLM-4.5 dẫn đầu với **`90.6%`**, nhỉnh hơn Claude Sonnet 4 (`89.5%`), Kimi K2 (`86.2%`), và Qwen3-Coder (`77.1%`) [1].

### Quy tắc thiết kế rút ra được (Design Rules)
1. **Ưu tiên chiều sâu + số Q-head khi nhắm Reasoning:** Với cùng ngân sách active parameters (~32B), giảm chiều rộng để tăng số tầng (92 tầng) và nhân số Q-head (96) kèm QK-Norm giúp tối đa hóa năng lực suy luận [1].
2. **Đóng gói dữ liệu theo đúng pha:** Tắt `best-fit packing` ở Pre-training để hưởng lợi tăng cường dữ liệu ngẫu nhiên, nhưng **bắt buộc bật** ở Mid-training để không cắt gãy mạch suy luận và mã nguồn liên file [1][9].
3. **Không làm "RL warmup ngắn" sau SFT dài:** Đã SFT ở `64K` thì chạy RL thẳng ở `64K`; rút ngắn trước sẽ gây unlearning không đảo ngược [1].
4. **Dùng hạ tầng phù hợp với phương sai thời gian rollout:** Độ dài đều → Sync đặt chung GPU; độ dài lệch mạnh do tương tác môi trường → Async tách riêng GPU qua Data Buffer [1][10].

### Điểm gãy & Bẫy thực chiến (Failure Modes & Anti-Patterns)
- **Tê liệt gradient vì kho đề tĩnh (Zero-Variance Trap):** Chạy GRPO lâu trên tập đề không phân tầng độ khó sẽ lãng phí phần lớn tài nguyên vào các batch toàn `0` hoặc toàn `1` [1].
- **Ô nhiễm dữ liệu trong Science RL:** Trộn câu hỏi trắc nghiệm chưa được chuyên gia xác thực vào vòng RL kéo tụt điểm GPQA-Diamond rõ rệt so với tập nhỏ nhưng sạch tuyệt đối [1].
- **Underfitting ẩn ở lịch WSD:** Chạy giai đoạn learning rate phẳng kéo dài (WSD) có thể khiến model tụt điểm kiến thức tổng quát (SimpleQA/MMLU) so với Cosine decay [1].

### Các vấn đề mở & Khoảng trống chưa khép kín (Unresolved Debates & Open Gaps)
- **Khoảng cách kiểm chứng quy mô lớn (*Scale-Up Ablation Gap*):** Như báo cáo tự thừa nhận, nhiều phát hiện RL quan trọng (curriculum 2 nấc, 64K 1 pha, token-weighted Code RL) chỉ được chứng minh bằng ablation trên mô hình nhỏ; mức độ khuếch đại chính xác ở mốc 355B vẫn là một khoảng mở [1].
- **Cơ chế lý thuyết của 2.5× Attention Heads:** Tại sao tăng gấp 2.5 lần số Q-heads không giảm training loss nhưng lại nâng điểm suy luận vẫn chưa có lý thuyết định lượng rõ ràng [1].
- **Khoảng cách trên tác vụ tìm kiếm sâu dài hơi:** Dù dẫn đầu nhiều nhóm mở, điểm BrowseComp của GLM-4.5 (`26.4%`) vẫn cách khá xa OpenAI o3 (`49.7%`), cho thấy bài toán suy luận kết hợp duyệt web sâu nhiều bước vẫn còn dư địa rất lớn [1].

> **Kiểm chứng nhanh trước khi chiết xuất note (2 câu ngắn cho bạn tự test):**
> 1. Giả sử team bạn vừa huấn luyện xong bản SFT biết suy luận dài `64K` token, nhưng sếp bảo: *"Chạy RL ở `8K` trước 1 tuần cho rẻ rồi tuần sau hẵng mở lên `64K`"* — bạn sẽ dùng dẫn chứng và ẩn dụ nào từ GLM-4.5 để phản biện?
> 2. Nếu hệ thống của bạn vừa phải train **Toán (GRPO)** vừa phải train **Coding Agent chạy Docker**, tại sao dùng chung đúng 1 kiểu lập lịch GPU cho cả hai lại là nước đi kém hiệu quả?

---

## 5. Seeds for Distillation (Next Actions)

Các ghi chú ứng viên nên tách dần vào hệ thống Obsidian sau khi đọc xong chương nguồn này:

- **Literature Notes (Gắn chặt nguồn cụ thể):**
  - `[[Lit - GLM-4.5 Technical Report (arXiv 2508.06471)]]`
  - `[[Lit - Auxiliary-Loss-Free Load Balancing for MoE (Wang et al., 2024)]]`
  - `[[Lit - Muon is Scalable for LLM Training (Liu et al., 2025)]]`
  - `[[Lit - slime Hybrid Sync-Async RL Infrastructure (THUDM, 2025)]]`
- **Evergreen Notes (Nguyên lý & đánh đổi độc lập ngữ cảnh):**
  - `[[Evergreen - Tách cân bằng tải khỏi hàm loss chính để tránh xung đột gradient]]`
  - `[[Evergreen - Training loss không phản ánh trọn vẹn năng lực suy luận nhiều bước]]`
  - `[[Evergreen - GRPO đòi hỏi phương sai điểm thưởng khác 0 để duy trì tín hiệu học]]`
  - `[[Evergreen - Ép độ dài ngắn trong RL sau long-CoT SFT gây quên kỹ năng không đảo ngược]]`
  - `[[Evergreen - Kiến trúc đồng bộ sụp hiệu suất khi phương sai thời gian rollout lớn]]`

---

## 6. Verified References

1. [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471) - GLM-4.5 Team, Zhipu AI & Tsinghua University (2025). Báo cáo kỹ thuật gốc trình bày trọn vẹn kiến trúc MoE sâu–hẹp 355B/32B, công thức dữ liệu 23T, Post-training 2 pha, Reasoning/Agentic RL, hạ tầng `slime` và bộ đánh giá 12 ARC + CC-Bench.
2. [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) - Lean Wang, Huazuo Gao et al., DeepSeek-AI (2024). Đề xuất cơ chế cân bằng tải MoE bằng `bias` động ngoài hàm loss chính, loại bỏ xung đột gradient làm giảm chất lượng mô hình ngôn ngữ.
3. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) - DeepSeek-AI (2024). Tài liệu chuẩn đối chiếu kiến trúc MoE quy mô 671B/37B với sigmoid routing, loss-free balancing và MTP mà GLM-4.5 kế thừa và điều chỉnh theo hướng sâu–hẹp.
4. [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) - Jingyuan Liu, Jianlin Su, Zhilin Yang et al., Moonshot AI & UCLA (2025). Chứng minh cách nhân rộng bộ tối ưu Muon (trực giao hóa bước cập nhật bằng Newton-Schulz) cho LLM lớn thông qua weight decay và cân chỉnh update RMS.
5. [Scaling Vision Transformers to 22 Billion Parameters](https://arxiv.org/abs/2302.05442) - Mostafa Dehghani et al., Google Research (2023). Phổ biến kỹ thuật QK-Norm chuẩn hóa Query và Key trước attention nhằm ngăn hiện tượng nổ attention logits ở quy mô lớn.
6. [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) - Fabian Gloeckle et al., Meta AI / FAIR (2024). Giới thiệu mục tiêu dự đoán đa token đồng thời giúp tăng hiệu quả học mã nguồn và mở khóa tăng tốc suy luận qua self-speculative decoding.
7. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) - Zhihong Shao et al., DeepSeek-AI (2024). Công trình gốc đề xuất thuật toán Group Relative Policy Optimization (GRPO) — nền tảng cho toàn bộ vòng Reasoning và Agentic RL của GLM-4.5.
8. [SemDeDup: Data-efficient learning at web-scale through semantic deduplication](https://arxiv.org/abs/2303.09540) - Amro Abbas et al., Meta AI (2023). Đề xuất phương pháp khử trùng lặp theo ngữ nghĩa bằng embedding, được GLM-4.5 dùng để dọn các trang web sinh từ template mà MinHash bỏ sót.
9. [Fewer Truncations Improve Language Modeling](https://arxiv.org/abs/2404.10830) - Hantian Ding et al., Amazon AI Labs (2024). Giới thiệu thuật toán Best-Fit Packing giảm cắt ngang tài liệu, được GLM-4.5 kích hoạt ở giai đoạn Mid-training để bảo toàn mạch suy luận và mã nguồn liên file.
10. [slime: An SGLang-native RL Post-Training Framework](https://github.com/THUDM/slime) - THUDM / Zhipu AI (2025). Kho mã nguồn mở của hạ tầng RL lai nối Megatron-LM, SGLang và Data Buffer hỗ trợ cả chế độ đồng bộ và bất đồng bộ cho Agentic RL.
11. [GLM-4.5 Official Repository](https://github.com/zai-org/GLM-4.5) - Z.ai / Zhipu AI (2025). Kho mã nguồn chính thức cung cấp trọng số GLM-4.5, GLM-4.5-Air và đường dẫn tới bộ đánh giá tái lập `glm-simple-evals` cùng dữ liệu quỹ đạo `CC-Bench`.