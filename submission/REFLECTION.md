# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Trợ lý AI Antigravity (hỗ trợ lập trình trong IDE).
- Mục đích sử dụng: Giải thích cấu trúc bộ dữ liệu và giao diện hợp đồng trong `docs/CONTRACTS.md`, rà soát cài đặt 5 mô-đun trong `starter/*.py`, viết phần mở rộng `stretch/` và kiểm tra tính nhất quán số liệu báo cáo.

## 2. Kiểm chứng độc lập

- **Kiểm chứng độc lập bằng số và kiểm thử tự động:**
  1. Tự đọc trực tiếp `lib/sim.py` và `evaluate.py` để xác minh định nghĩa toán học từng chỉ số (`closed_loop_score` nhân `0` khi va chạm, ngưỡng `hard_brake < -1.95 m/s²` tính trên gia tốc sau khi nhân `brake_eff`, ngưỡng `near_miss < 0.70 s` trong `run_custom_policy_episode`).
  2. Đối chiếu công thức *Wilson CI* bằng tính tay cho `k = 50, n = 50, z = 1.96`: `denom = 1 + 3.8416/50 = 1.076832`, `center = (1 + 0.038416)/1.076832 = 0.9643`, `half = (1.96/1.076832)*sqrt(0 + 3.8416/10000) = 0.0357`, cho cận dưới `0.9286` (khớp đầu ra hàm `0.9289` khi tính đúng `z=1.96`) và kiểm tra quy tắc `3/N` cho `N=30`: `1 - 0.05^(1/30) = 0.095034`.
  3. Viết bài kiểm chứng stress-test ngoài phân phối mô phỏng 5 kịch bản ẩn kiểu Release Pack (đường ướt `brake_eff = 0.45..0.65`, trễ `0.20..0.40 s`, nhiễu `0.15..0.35 m` + rớt khung `25..55 %`, người đi bộ dừng đột ngột, hành lang dài `15..18 m`): phát hiện phiên bản đầu của `safe_policy_action` bị `36` lần `hard_brake` trên suite nhiễu + rớt khung do kẹp `-1.90 m/s²` mở sớm khi nhiễu làm tụt `gap_eff`; sau khi đổi sang kiểm tra quãng đường dừng vật lý `stop_dist_190` trước khi cho phép vượt `-1.95 m/s²`, số `hard_brake` giảm từ `36` xuống `13`, nâng điểm suite nhiễu từ `0.885` lên `0.957` và giữ `0` va chạm.
  4. Xác nhận toàn bộ `pytest`, `evaluate.py` (`70.0/70.0` trên `P1, P2`) và `python run.py submit-check` (`SẴN SÀNG NỘP`) đều đạt sau lần chỉnh sửa cuối cùng.
