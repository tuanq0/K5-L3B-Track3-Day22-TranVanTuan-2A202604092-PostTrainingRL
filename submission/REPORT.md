# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | _(điền)_ |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | _(điền)_ |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | _(điền)_ |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Nguồn `results/dev.json` (`source=own`), 160 prompt / 2.400 completion. pass@1: Base 0.5547, GRPO 0.9859 (Δ +0.43125; CI 95% [0.3875, 0.4734]), DAPO 0.9984 (Δ +0.44375; CI [0.4000, 0.4859]). pass@4: Base 0.8125, cả hai 1.0000 (Δ +0.1875; CI [0.13125, 0.24375]). format rate: Base 0.99375, GRPO 0.99875, DAPO 1.0000; cả bốn họ đều cải thiện pass@1 so với Base. Đặt ngưỡng pass@1 Δ ≥ 0.10 và cận dưới CI > 0.30 để yêu cầu cải thiện đáng kể, có khoảng đệm so với mức nhỏ nhất quan sát được (GRPO 0.3875); pass@4 Δ ≥ 0.10 để tránh suy giảm năng lực lấy mẫu; format ≥ 0.99 để giữ chất lượng định dạng cao; giảm pass@1 tối đa mỗi họ 0.05 để ngăn hồi quy đáng kể ở bất kỳ họ nào. Cả GRPO và DAPO đều qua các ngưỡng trên dev; quyết định dev chọn DAPO do Δ pass@1 cao hơn. CI bootstrap ghép cặp theo ID/họ phản ánh bất định lấy mẫu trên dev, không chứng minh tổng quát hóa ngoài các họ và dữ liệu này. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | _(điền)_ |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | _(điền)_ |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.
