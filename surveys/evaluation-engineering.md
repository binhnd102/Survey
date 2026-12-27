---
type: raw
status: active
title: "Survey: Evaluation Engineering"
topic: "Evaluation Engineering"
date: 2026-12-27
tags:
  - survey
  - evaluation-engineering
  - llm-evals
summary: "Khảo sát chuyên sâu về kỹ thuật đánh giá hệ thống AI/LLM: từ tư duy phi tất định, LLM-as-a-Judge & G-Eval, Criteria Drift, đến sai số chuẩn thống kê và độ tin cậy pass^k cho AI Agents."
---
# Survey: Evaluation Engineering

## 1. Problem Formulation & Motivation

- **The Core Problem:** Trong kỹ thuật phần mềm truyền thống (deterministic software), kiểm thử (unit/integration testing) dựa trên tính tất định: cùng một đầu vào $x$ luôn cho ra một đầu ra $y$ duy nhất có thể kiểm chứng bằng toán tử so sánh chính xác (`assert y == expected`). Khi chuyển sang các hệ thống dựa trên Large Language Models (LLMs) và AI Agents, mô hình tất định này sụp đổ vì bốn rào cản cốt lõi [1][2][8]:
  1. **Không gian đầu ra mở và phi tất định (Open-ended & Stochastic Output Space):** Một câu hỏi có thể có vô số câu trả lời đúng với cách diễn đạt khác nhau, và cùng một prompt có thể sinh ra kết quả khác nhau giữa các lần chạy (trials) do cơ chế lấy mẫu xác suất [7][8].
  2. **Sự thiếu hụt của các thước đo truyền thống:** Các thước đo khớp bề mặt (như BLEU, ROUGE) tương quan rất kém với đánh giá của con người trên các tác vụ sinh văn bản sáng tạo, suy luận hoặc hội thoại đa lượt [3][4].
  3. **Bẫy tối ưu hóa đơn chiều (Single-metric Tunnel Vision):** Các benchmark học thuật cũ thường chỉ tập trung vào độ chính xác (accuracy), bỏ qua các thuộc tính sống còn trong production như độ hiệu chuẩn (calibration), độ bền vững (robustness), độ công bằng (fairness), độc tính (toxicity) và hiệu suất chi phí/độ trễ (efficiency) [2].
  4. **Nhiễu thống kê và ảo giác cải tiến (Statistical Noise):** Việc báo cáo điểm eval như một con số đơn lẻ không kèm sai số chuẩn (standard error) khiến các nhóm kỹ sư thường xuyên đưa ra quyết định sai lầm dựa trên những chênh lệch nhỏ mang tính ngẫu nhiên [6].

- **Scope & Mental Model:** **Evaluation Engineering** là kỷ luật kỹ thuật thiết kế, xây dựng, hiệu chuẩn (calibrate) và vận hành các hệ thống đo lường tự động hóa cho sản phẩm AI/LLM xuyên suốt vòng đời phát triển (từ offline CI/CD đến online monitoring) [1][8][10]. Bản đồ tư duy của lĩnh vực này gồm 4 tầng kết nối chặt chẽ:

~~~text
[1. Task & Dataset Design] --> [2. Execution & Agent Harness] --> [3. Grading / Scorers] --> [4. Statistical Analysis]
  - Unambiguous specs            - Isolated environments            - Code-based (deterministic)  - Error bars (CLT / Clustered)
  - Balanced positive/negative   - Multi-trial sampling (K runs)    - Model-based (LLM-as-Judge)  - Paired difference testing
  - Reference solutions          - Transcript & state capture       - Human-in-the-loop (SME)     - pass@k vs. pass^k reliability
~~~

---

## 2. High-Level Taxonomy (Overview Matrix)

| Approach / Paradigm | Core Mechanism | Assumptions / Prerequisites | Key Trade-off | Primary Sources |
| :--- | :--- | :--- | :--- | :--- |
| **Code-based / Deterministic Graders** | Dùng unit tests, regex, static analysis, hoặc kiểm tra trạng thái cuối của môi trường (DB/filesystem state) để chấm điểm nhị phân. | Tác vụ có đặc tả rõ ràng, đầu ra hoặc trạng thái môi trường có thể kiểm chứng bằng chương trình. | Nhanh, rẻ, khách quan, dễ debug nhưng dễ gãy (brittle) với các biến thể đúng hợp lệ và không đánh giá được sắc thái ngôn ngữ. | [7][8] |
| **LLM-as-a-Judge (Model-based Graders)** | Dùng một LLM mạnh chấm điểm trực tiếp (direct scoring), so sánh cặp (pairwise), hoặc chấm theo rubric có/không có đáp án tham chiếu. | LLM giám khảo có năng lực suy luận đủ cao và đã được hiệu chuẩn (calibrated) với nhãn của con người. | Mở rộng quy mô tốt (scalable) và có thể giải thích (explainable), nhưng phi tất định, tốn chi phí và dính nhiều thiên kiến hệ thống (position, verbosity, self-bias). | [3][4][9] |
| **Human-in-the-Loop & Mixed-Initiative Alignment** | Chuyên gia (SME) chấm mẫu, đồng thời dùng công cụ hỗ trợ (như EvalGen) để sinh và chọn lọc bộ assertion khớp nhất với ý định con người. | Có chuyên gia miền (domain experts) sẵn sàng tham gia gắn nhãn và lặp lại tiêu chí (iterative refinement). | Tiêu chuẩn vàng (gold standard) về chất lượng, khắc phục khoảng trống căn chỉnh (alignment gap), nhưng chậm và đắt ở quy mô lớn. | [5][8][10] |
| **Holistic Multi-Metric Benchmarking** | Chuẩn hóa điều kiện đánh giá trên nhiều kịch bản (scenarios) và đo đồng thời nhiều chỉ số (accuracy, calibration, robustness, fairness...). | Cần một taxonomy rõ ràng về không gian kịch bản và chấp nhận rằng mọi benchmark đều không hoàn chỉnh. | Cho cái nhìn toàn diện về đánh đổi (trade-offs) giữa các thuộc tính, nhưng tốn tài nguyên tính toán và khó phản ánh đặc thù từng sản phẩm cụ thể. | [1][2] |
| **Statistical & Reliability Evaluation** | Áp dụng suy luận thống kê (sai số chuẩn CLT, phân tích ghép cặp, cluster SE) và chỉ số độ tin cậy đa lần chạy ($\text{pass}^k$). | Cần cỡ mẫu câu hỏi đủ lớn ($n$) hoặc lặp lại số lần chạy ($K$ trials) để ước lượng phương sai. | Biến eval từ "cảm tính" thành quyết định khoa học có kiểm soát sai số loại I/II, nhưng đòi hỏi chi phí chạy lặp và thiết kế thí nghiệm chặt chẽ. | [6][7] |

---

## 3. Deep-Dive into Core Mechanisms

### 3.1 Holistic Multi-Metric Evaluation (HELM)
- **How it works under the hood:** Thay vì coi đánh giá là một bảng điểm accuracy đơn lẻ, khung **HELM** (Holistic Evaluation of Language Models) của Stanford CRFM hình thức hóa không gian đánh giá thành một ma trận hai chiều: **Scenarios** (kịch bản sử dụng thực tế, ví dụ QA, IR, Summarization) $\times$ **Metrics** (các tiêu chí mong muốn) [2]. Nguyên lý vận hành dựa trên ba trụ cột: (1) *Broad coverage & recognition of incompleteness*, (2) *Multi-metric measurement* (đo đồng thời 7 chỉ số: accuracy, calibration, robustness, fairness, bias, toxicity, efficiency), và (3) *Standardization* (kiểm soát cùng một chiến lược prompting cho mọi mô hình) [2].
- **Strengths & Blind spots:** HELM giúp nhận diện rõ sự đánh đổi giữa các thuộc tính. Tuy nhiên, trong kỹ thuật sản phẩm, các public benchmark chuẩn hóa này thường không phản ánh đúng phân phối dữ liệu và yêu cầu nghiệp vụ riêng của từng ứng dụng cụ thể [8][10].

### 3.2 LLM-as-a-Judge & G-Eval Mechanics
- **How it works under the hood:** Zheng et al. (2023) hệ thống hóa 3 biến thể của **LLM-as-a-Judge**: (1) *Pairwise comparison*, (2) *Single-answer grading*, và (3) *Reference-guided grading* [3]. Để khắc phục tình trạng chấm điểm nguyên bị dồn cục (ví dụ dồn vào điểm 3/5), **G-Eval** kết hợp *Auto Chain-of-Thought (CoT)* với cơ chế **tính điểm liên tục có trọng số xác suất token (probability-weighted continuous scoring)** [4]:

$$\text{score} = \sum_{i=1}^{n} p(s_i) \times s_i$$

Trong đó $s_i \in \{1, 2, \dots, n\}$ là tập điểm rời rạc trong rubric và $p(s_i)$ là xác suất token của điểm $s_i$ [4].
- **Concrete example & Systematic Biases:** Trên MT-Bench, chuyển sang *reference-guided judge* giúp tỷ lệ thất bại giảm từ **70% xuống còn 15%** [3]. Eugene Yan (2024) khuyến nghị ưu tiên chấm nhị phân (binary pass/fail) và đo độ đồng thuận bằng Cohen's $\kappa$ [9]. Điểm mù lớn nhất là các thiên kiến hệ thống: *Position bias* (khắc phục bằng hoán đổi vị trí 2 lần) và *Self-enhancement bias* (GPT-4 thiên vị chính mình cao hơn **10%**, Claude-v1 cao hơn tới **25%**) [3][4].

### 3.3 Human-in-the-Loop Alignment & Criteria Drift
- **How it works under the hood:** Nghiên cứu **EvalGen** ("Who Validates the Validators?") của Shankar et al. (2024) chỉ ra hiện tượng **Criteria Drift** (trôi dạt tiêu chí): người dùng cần tiêu chí để chấm điểm đầu ra, *nhưng chính quá trình đọc và chấm điểm đầu ra lại giúp họ khám phá và định hình lại tiêu chí thực sự của mình* [5].
- **Practical takeaway:** EvalGen áp dụng quy trình *mixed-initiative* (LLM gợi ý tiêu chí và sinh assertion ứng viên, con người chấm phản hồi nhị phân trên tập mẫu, thuật toán chọn tập assertion cân bằng giữa coverage và false failure rate), biến việc xây dựng eval thành vòng lặp tiến hóa liên tục [5][10].

### 3.4 Statistical Rigor & Error Bars in Evals
- **How it works under the hood:** Evan Miller (2024) xem điểm eval $\bar{s}$ là trung bình mẫu của $n$ câu hỏi rút ra từ một siêu tổng thể [6]:
  1. **Single-model Standard Error:** Theo CLT, $SE = \sqrt{\frac{\text{Var}(s)}{n}}$ và $\text{CI}_{95\%} = \bar{s} \pm 1.96 \times SE_{\text{CLT}}$ [6].
  2. **Clustered Questions:** Khi nhiều câu hỏi chia sẻ chung ngữ cảnh, cần dùng *clustered standard error* (thực nghiệm có thể **lớn hơn gấp 3 lần** naive SE) [6].
  3. **Paired Comparison:** So sánh mô hình A và B trên *cùng một bộ câu hỏi* giúp giảm phương sai miễn phí nhờ tương quan dương ($\text{Cov}(s_A, s_B) > 0$) [6]:

$$\text{Var}(\hat{\mu}_{A-B, \text{paired}}) = \frac{\text{Var}(s_A) + \text{Var}(s_B) - 2\text{Cov}(s_A, s_B)}{n}$$

  4. **Power Analysis:** Cỡ mẫu tối thiểu để phát hiện chênh lệch $\delta$ với mức ý nghĩa $\alpha$ và lực thống kê $1-\beta$ [6]:

$$n = \frac{(z_{\alpha/2} + z_\beta)^2 \left(\omega^2 + \frac{\sigma_A^2}{K_A} + \frac{\sigma_B^2}{K_B}\right)}{\delta^2}$$

- **Practical rules:** Một benchmark mới nên có ít nhất **1.000 câu hỏi độc lập**; ngoài ra **không nên hạ sampling temperature về $T=0$ chỉ để giảm phương sai** vì làm tròn xác suất sang phân phối Bernoulli có thể làm *tăng* phương sai [6].

### 3.5 Agentic Evaluation & Reliability Metrics ($\text{pass}@k$ vs. $\text{pass}^k$)
- **How it works under the hood:** Đánh giá AI Agents đòi hỏi **Evaluation Harness** chạy mỗi *trial* trong môi trường sạch cách ly, ghi lại toàn bộ *transcript* và chấm điểm dựa trên *outcome* (trạng thái cuối của môi trường) [7][8]. **$\tau$-bench** (Yao et al., 2024) đề xuất chỉ số độ tin cậy **$\text{pass}^k$** — xác suất **tất cả $k$ lần thử độc lập** đều thành công [7]:

$$\text{pass}^k = \mathbb{E}_{\text{task}} \left[ \frac{\binom{c}{k}}{\binom{n}{k}} \right]$$

- **Concrete example:** Trên $\tau$-bench, `gpt-4o` đạt $\text{pass}^1 \approx 61\%$ (retail), nhưng **$\text{pass}^8$ tụt xuống dưới $25\%$** [7]. Anthropic (2026) phân tách rõ **Capability Evals** (tác vụ khó, pass rate thấp để định hướng cải tiến) và **Regression Evals** (pass rate ~100% để ngăn suy giảm chất lượng) [8].

---

## 4. Empirical Findings, Trade-offs & Boundary Conditions

- **Design Rules:**
  - **Bắt đầu sớm với 20–50 tasks từ lỗi thực tế:** Giai đoạn đầu effect size lớn nên tập nhỏ đã đủ tạo tín hiệu mạnh [8].
  - **Tác vụ không mơ hồ + Reference Solution:** Hai chuyên gia độc lập phải đi đến cùng phán quyết pass/fail; luôn kèm đáp án tham chiếu [8].
  - **Cân bằng hai chiều (Balanced Problem Sets):** Kiểm thử cả trường hợp *nên* và *không nên* kích hoạt hành vi [8].
  - **Chấm kết quả cuối & Đọc transcript định kỳ:** Tránh chấm cứng đường đi (gây false negative) và luôn đọc transcript các ca thất bại [8][10].

- **Failure Modes & Anti-Patterns:**
  - **Broken Task Signal:** 0% $\text{pass}@100$ ở mô hình frontier thường do tác vụ bị lỗi hoặc đặc tả thiếu [8].
  - **Missing Do-Nothing Baseline:** Cần báo cáo baseline "không làm gì" khi bộ test có các tác vụ cố tình không giải được [7].
  - **Reward Hacking & Eval Saturation:** Substring checks dễ bị qua mặt; khi pass rate chạm ~100%, bộ eval bị bão hòa [8].

---

## 5. Seeds for Distillation (Next Actions)

- **Literature Notes:**
  - `[[Lit - Zheng et al 2023 - Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena]]`
  - `[[Lit - Miller 2024 - Adding Error Bars to Evals]]`
  - `[[Lit - Shankar et al 2024 - Who Validates the Validators and Criteria Drift]]`
  - `[[Lit - Yao et al 2024 - tau-bench and pass^k Reliability Metric]]`
  - `[[Lit - Anthropic 2026 - Demystifying Evals for AI Agents]]`
- **Evergreen Notes:**
  - `[[Evergreen - Criteria Drift means evaluation rubrics must co-evolve with inspecting outputs]]`
  - `[[Evergreen - Paired evaluation differences give free variance reduction when comparing models]]`
  - `[[Evergreen - Capability evals drive progress while regression evals protect against backsliding]]`
  - `[[Evergreen - Pass^k exposes agent unreliability that average pass@1 hides]]`
  - `[[Evergreen - Grade outcomes not paths to avoid brittle agent evaluations]]`

---

## 6. Verified References

1. [A Survey on Evaluation of Large Language Models](https://arxiv.org/abs/2307.03109) — Yupeng Chang et al. (ACM TIST, 2023/2024).
2. [Holistic Evaluation of Language Models (HELM)](https://arxiv.org/abs/2211.09110) — Percy Liang et al., Stanford CRFM (TMLR, 2022/2023).
3. [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) — Lianmin Zheng et al. (NeurIPS, 2023).
4. [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://arxiv.org/abs/2303.16634) — Yang Liu et al. (2023).
5. [Who Validates the Validators? Aligning LLM-Assisted Evaluation of LLM Outputs with Human Preferences](https://arxiv.org/abs/2404.12272) — Shreya Shankar et al. (UIST, 2024).
6. [Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations](https://arxiv.org/abs/2411.00640) — Evan Miller (2024).
7. [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/html/2406.12045v1) — Shunyu Yao et al., Sierra (2024).
8. [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) — Anthropic (2026).
9. [Evaluating the Effectiveness of LLM-Evaluators (aka LLM-as-Judge)](https://eugeneyan.com/writing/llm-evaluators) — Eugene Yan (2024).
10. [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/index.html) — Hamel Husain (2024).