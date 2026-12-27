---
type: raw
status: active
topic: "Context Engineering for AI Agents"
date: 2026-12-26
tags:
  - survey
  - agents
  - context-engineering
---
# Survey: Context Engineering for AI Agents

## 1. Core Problem
Khi LLM Agents hoạt động qua nhiều lượt gọi công cụ (multi-turn tool use), cửa sổ ngữ cảnh (context window) nhanh chóng bị phình to bởi log thừa, JSON dài và lịch sử hội thoại cũ. Hiện tượng **Context Rot** xảy ra khi độ chính xác suy luận giảm dần theo độ dài ngữ cảnh, ngay cả khi chưa chạm giới hạn token tối đa.

> **Nguyên lý cốt lõi:** Context Engineering là bài toán tối ưu hóa mật độ tín hiệu trên mỗi token (signal-to-noise ratio) đưa vào LLM tại đúng thời điểm cần thiết.

## 2. Four Pillars of Context Management

| Chiến lược | Cơ chế chính | Khi nào nên dùng | Rủi ro |
| :--- | :--- | :--- | :--- |
| **Write** | Lưu nháp (scratchpad) và bộ nhớ ngoài ra file/DB | Tác vụ dài nhiều bước | Tốn thêm I/O latency |
| **Select** | RAG, tool filtering, nạp đúng chunk liên quan | Kho tri thức lớn | Bỏ sót ngữ cảnh nếu retrieval kém |
| **Compress** | Tóm tắt lịch sử (compaction) & cắt tỉa tool output | Hội thoại vượt ngưỡng token | Mất chi tiết tinh vi (lossy) |
| **Isolate** | Tách ngữ cảnh qua Sub-agents độc lập | Tác vụ song song hoặc đa miền | Khó tổng hợp trạng thái chung |

## 3. Attention Budget Formulation
Giả sử hiệu năng truy xuất thông tin của mô hình suy giảm theo hàm của tổng số token $L$ và tỷ lệ nhiễu $\eta \in [0, 1]$:

$$\text{Effective Recall}(L, \eta) \propto \frac{1 - \eta}{1 + \alpha \log(L / L_0)}$$

Mục tiêu của hệ thống là giữ $L$ nhỏ và $\eta \to 0$ thông qua **progressive disclosure** (chỉ nạp chi tiết khi agent thực sự cần).