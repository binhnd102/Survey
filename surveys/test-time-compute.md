---
type: raw
status: active
topic: "Test-Time Compute Scaling"
date: 2026-12-25
tags:
  - survey
  - inference
  - reasoning
---
# Survey: Test-Time Compute Scaling

## 1. Motivation
Thay vì chỉ tăng kích thước tham số lúc huấn luyện (pre-training scaling), **Test-Time Compute Scaling** đầu tư thêm FLOPs tại thời điểm suy luận (inference) để mô hình "suy nghĩ" kỹ hơn trên các bài toán khó (toán, lập trình, lập kế hoạch).

## 2. Primary Scaling Paradigms

1. **Parallel Sampling (Best-of-N / Majority Voting):** Sinh $N$ lời giải độc lập rồi chọn đáp án tốt nhất bằng Process Reward Model (PRM) hoặc biểu quyết đa số.
2. **Sequential Revision (Self-Refinement):** Mô hình tự đọc lại nháp trước đó, phát hiện lỗi sai và sửa lặp đi lặp lại trong chuỗi suy luận (Chain-of-Thought).
3. **Tree Search (MCTS / Beam Search):** Kết hợp mở rộng nhánh song song với hàm đánh giá từng bước để cắt tỉa các nhánh suy luận sai sớm.

## 3. Compute-Optimal Trade-off
Với ngân sách tính toán cố định $C_{\text{test}}$, việc phân bổ giữa kích thước mô hình $M$ và số token suy luận $T$ phụ thuộc vào độ khó của bài toán:

$$C_{\text{test}} \approx 2 \cdot M \cdot T$$

- **Bài toán dễ:** Ưu tiên mô hình nhỏ + ít token suy luận.
- **Bài toán trung bình:** Tăng $N$ (Best-of-N) kết hợp Verifier thường hiệu quả hơn dùng mô hình lớn gấp 10 lần.
- **Bài toán cực khó:** Cần kết hợp mô hình nền mạnh với sequential reasoning dài.