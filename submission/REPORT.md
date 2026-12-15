# Báo cáo & Phiếu phát hành v2 · Lab Day 28 (Buổi 13)

- **MSHV:** 2A202603534
- **Họ và tên:** Lê Sông Thao
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Bộ nhận thức `det-v2` có độ trễ trung bình ~27 ms (nhỏ hơn ngân sách 33,3 ms ở 30 Hz). Khi phát lại theo thời gian thực trên cảnh đông người, tỷ lệ rớt khung có bằng 0 % không? | Không bằng 0 %. Trung bình ~27 ms bị che lấp phần đuôi phân phối (*tail latency*): ở cảnh đông người nhiều vật thể, độ trễ vọt quá 33,3 ms gây rớt khung rõ rệt. |
| 2 | Planner `EgoMLP` chỉ đọc lịch sử tốc độ 1,5 s qua của chính robot (không nhìn vật cản) sẽ xếp hạng cao hay thấp trên sai số L2 vòng hở? Và chuyện gì xảy ra khi cho tự cầm lái vòng kín? | Đứng hạng rất cao (L2 rất thấp) ở vòng hở nhờ bám đường tắt (*shortcut*) quán tính vận tốc, nhưng ở vòng kín sẽ va chạm nặng vì không thấy vật cản. |
| 3 | Nếu giữ nguyên chuyển động đã ghi của xe bám đuôi trong log (phát lại không phản ứng), planner an toàn phanh sớm trước người đi bộ sẽ gặp hiện tượng gì? | Xe bám đuôi không giảm tốc theo robot nên sẽ húc đuôi robot, sinh ra các vụ va chạm đuôi giả làm loại nhầm planner an toàn. |
| 4 | Chạy thử 30 lượt đêm mưa không xảy ra va chạm nào (`0/30`): có đủ bằng chứng kết luận xác suất va chạm dưới 1 % ở mức tin cậy 95 % không? | Không đủ. Theo quy tắc `3/N` ở mức tin cậy 95 %, `0/30` chỉ chặn trên được khoảng `3/30 = 10 %` (chính xác ~9,5 %), cao hơn hẳn ngưỡng 1 %. |
| 5 | Khi huấn luyện bù dữ liệu vòng kín bằng thuật toán DAgger (`PercMLP_plus`), sai số L2 vòng hở so với nhật ký người lái sẽ giảm (tốt hơn) hay tăng (kém hơn) so với `PercMLP`? | Có thể tăng nhẹ (kém hơn một chút) trên L2 vòng hở vì mô hình phải phân bổ năng lực cho các trạng thái sửa sai ngoài phân phối log tĩnh, đổi lại an toàn hơn hẳn ở vòng kín. |

## 2. Phát lại nhật ký và kiểm toán lát cắt (CP1 · Chặng 1 của Phiếu phát hành)

- Trường còn thiếu trong thẻ kê khai lỗi (`incomplete_manifest`): `model_sha256` — hậu quả nếu thiếu trường này: không thể truy vết chính xác phiên bản trọng số mô hình đã tạo ra kết quả phát lại, làm sai lệch kiểm toán khi so sánh hai lần chạy (`gpu_rerun` khớp `max_abs_diff = 4e-05 <= 1e-4`, trong khi lỗi thứ tự thông điệp `buggy_order_scores` lệch tới `0.22`, `mismatch_ratio = 2.67 %`).
- Độ trễ trung bình của `det-v2` = `26.61` ms (`v1` = `18.64` ms), nhưng tỷ lệ rớt khung thời gian thực `v2_frame_drop_rate` = `11.67 %` (`0.1167`, vượt ngưỡng `2.0 %`; trong khi `v1` = `0.0 %`).
- Lát cắt bị suy giảm trên `det-v2`: `day_occluded` (mức thay đổi Recall = `-8.4 điểm %` (`-0.084`), từ `0.741` xuống `0.657`, vượt ngưỡng cho phép `-2.0 điểm %`; trong khi `night_rain` tăng `+0.446` và `night_clear` tăng `+0.081`, `day_clear` thay đổi `-0.008`).

## 3. Vòng hở so với Vòng kín (CP2 · Chặng 2)

- Hạng 1 vòng hở (L2 thấp nhất): `EgoMLP` (`ADE` = `0.0315` m) · Hạng 1 vòng kín: `PercMLP_plus` (`score` = `1.000`, `crash_rate = 0.0 %`; xếp ngay sau là `SafeRule` với `score = 0.985`, `crash_rate = 0.0 %`).
- Hệ số tương quan hạng Spearman `spearman_goodness_corr` = `-0.200`. Giải thích cơ chế shortcut của `EgoMLP` và lệch phân phối trạng thái (*covariate shift*) của `PercMLP` (đối chiếu `results/fig_cp2_open_vs_closed.png`):
  - **Bảng xếp hạng vòng hở (`ADE` tăng dần):** `EgoMLP` (`0.0315` m) > `ConstVel` (`0.2552` m) > `SafeRule` (`0.4095` m) > `PercMLP_plus` (`0.6025` m) > `PercMLP` (`0.8959` m).
  - **Bảng xếp hạng vòng kín (`score` giảm dần):** `PercMLP_plus` (`1.000`, crash `0 %`) > `SafeRule` (`0.985`, crash `0 %`) > `EgoMLP` (`0.7392`, crash `11.67 %`) > `PercMLP` (`0.6767`, crash `16.67 %`) > `ConstVel` (`0.0533`, crash `93.33 %`).
  - **Cơ chế shortcut của `EgoMLP`:** trên dữ liệu log chạy thẳng ổn định, vận tốc bước kế tiếp có tự tương quan rất cao với chuỗi vận tốc `1.5 s` vừa qua. `EgoMLP` học mẹo ngoại suy quán tính từ `v_hist_mean` mà không hề đọc `obs_gap` hay `obs_v_lead`, nhờ vậy khớp log vòng hở gần như hoàn hảo (`0.0315 m`). Nhưng khi chạy vòng kín, robot hoàn toàn "mù" trước vật cản cắt ngang nên gây va chạm (`11.67 %`).
  - **Lệch phân phối (*covariate shift*) & giới hạn lực phanh BC của `PercMLP`:** trong log lái bình thường của con người, phần lớn tình huống đều êm ái nên lực phanh hiếm khi vượt `0.68 m/s²`. Khi học bắt chước (*Behavior Cloning*, BC), `PercMLP` học cứng trần phanh `-0.68 m/s²`. Trong vòng kín khi gặp cắt ngang sát ngoài phân phối log chuẩn, sai số tích luỹ khiến xe tiến vào vùng `gap` hẹp nhưng trần `-0.68 m/s²` không đủ hãm kịp, dẫn đến tỷ lệ va chạm `16.67 %` trên 60 kịch bản và `100 %` trên lưới cắt ngang sát.

## 4. Kịch bản và Tác nhân phản ứng (CP3 · Chặng 4–5)

- Số va chạm đuôi giả được loại bỏ khi chuyển từ `replay` sang `reactive`: `58` lượt (giảm từ `58/60` vụ va chạm ở chế độ `replay` xuống `0/60` vụ ở chế độ `reactive`; `SafeRule` đạt `p10_min_ttc = 1.599 s`).
- Độ bao phủ miền vận hành của 90 đoạn log tự nhiên: `9` / 20 ô (`coverage_ratio` = `0.45`, còn `11` ô trống).
- Tỷ lệ ô va chạm trên lưới cắt ngang 30 biến thể (`6 khoảng hở × 5 mức trễ`): `PercMLP` = `100.0 %` (`1.0`, `critical_gaps = inf` ở mọi mức trễ `0–300 ms`) so với `PercMLP_plus` = `0.0 %` (`0.0`, `critical_gaps = 1.4 m` ở mọi mức trễ) (`results/fig_cp3_cutin_grid.png`).

## 5. Thống kê Wilson, Oracle Substitution và Cổng phát hành (CP4–CP5 · Chặng 3, 6 và 7)

- Khoảng tin cậy Wilson 95 % trên 60 kịch bản ghép cặp: `v1` = `[0.7389, 0.9190]` (tỷ lệ đạt `85.0 %`), `v2_monolith` = `[0.4089, 0.6537]` (`53.33 %`), `v2_staged_patch` = `[0.9114, 0.9971]` (`98.33 %`); khoảng **Scene-Cluster Bootstrap 95 %** của `v2_staged_patch` = `[0.9500, 1.0000]`; số cặp bất đồng (`discordant_pairs`) = `10` (`v1_only = 1`, `v2_only = 9`, `both_pass = 50`, `both_fail = 0`, `net_gain_rate = +13.33 %`).
- Cận trên xác suất va chạm khi 0/30 lượt lỗi (`rule_of_three_upper_bound`) = `0.095034` (`9.50 %`).
- Kết quả **Oracle Substitution** trên dữ liệu MSHV của bạn: nút thắt số 1 là khối `perception` (mức tăng thành công `+0.35`, từ gốc `0.5333` lên `0.8833` khi thay nhận thức chuẩn; so với thay `planner` tăng `+0.0833` và `delay` là `-0.0333`).
- Tham số **lá chắn an toàn (`tune_safety_shield`)** bọc `PercMLP`: `shield_ttc_s` = `1.1` s, `shield_brake` = `1.6` m/s² → tỷ lệ va chạm trên 36 kịch bản kiểm tra tách riêng (*held-out*) giảm xuống `0.0` (`0.0 %`) (điểm vòng kín = `1.000`).
- **Quyết định cuối cùng của Cổng phát hành 6 quy tắc (`results/release_sheet.json`):**
  - `v2_monolith`: quyết định = `ROLLBACK`, các quy tắc bị chặn = `R2_realtime_latency`, `R3_slice_non_regression`, `R4_closed_loop_wilson`, `R5_scenario_grid_safety`, `R6_latency_robustness` (kích hoạt ngưỡng `ROLLBACK` do `reactive_grid_crash_rate = 1.0 > 0.40`).
  - `v2_dagger_only`: quyết định = `HOLD`, các quy tắc bị chặn = `R2_realtime_latency`, `R3_slice_non_regression`, `R4_closed_loop_wilson`, `R6_latency_robustness`.
  - `v2_staged_patch`: quyết định = `PROMOTE`, các quy tắc bị chặn = không có (`[]`, đạt cả 6/6 quy tắc với `frame_drop_rate = 0.005`, `min_slice_delta = -0.005`, `wilson_low = 0.9114`, `grid_crash_rate = 0.0`, `stress_200ms_success = 0.9833`).
  - Phương án được chọn triển khai `selected_candidate` = `v2_staged_patch` (`action` = `PROMOTE`).
- Đường cong `latency_stress_curve` trong `results/cp5_release_gate.json` (thành công của `v1`, `v2` chưa vá và `v2` đã vá ở `0 / 100 / 200 ms`) bạn đo được là: `v1 = [0.85, 0.85, 0.85]`, `v2_unpatched_det = [0.60, 0.60, 0.60]`, `v2_patched = [0.9833, 0.9833, 0.9833]`, độ suy giảm `v2_unpatched_drop_0_to_200ms = 0.0`. Đường cong này hoàn toàn **phẳng** trong dải `0–200 ms`, vì trên hành lang tốc độ `1.4–2.0 m/s` này độ trễ truyền lệnh thêm `200 ms` vẫn nằm trong biên an toàn của các planner; sự chênh lệch lớn giữa `v2_unpatched_det` (`0.60`) và `v2_patched` (`0.9833`) chủ yếu đến từ **độ trễ nhận diện (`det_detect_delay`) và việc bỏ sót vật cản (`det_missed`)**, không phải do `200 ms` trễ truyền lệnh. Vì vậy, quy tắc `R6` đạt **không** đủ để kết luận hệ thống chịu được độ trễ lớn hơn (cần kiểm tra từ `0.3–0.4 s` trở lên như đã minh chứng thêm ở phần Stretch ST2).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã sửa ở đâu và nếu để sót sẽ làm sai lệch phiếu phát hành thế nào?
  - `B1` (`starter/replay.py`, hàm `realtime_drop_rate`): bản lỗi so `np.mean(lat) > budget_ms` trả `0.0` cho `det-v2` dù có `11.67 %` khung vượt `33.3 ms`, làm lọt quy tắc `R2_realtime_latency`.
  - `B2` (`starter/open_vs_closed.py`, hàm `closed_loop_score`): bản lỗi chỉ trừ `0.25` khi va chạm thay vì nhân `0.0`, thổi phồng điểm vòng kín của `EgoMLP`/`PercMLP`/`ConstVel` và che lấp mức độ nguy hiểm của va chạm.
  - `B3` (`starter/diagnosis.py`, hàm `rule_of_three_upper_bound`): bản lỗi trả `0.0` khi `0/30` lỗi, tạo ảo giác an toàn tuyệt đối thay vì cận trên thực tế `9.50 %`.
  - `B4` (`starter/release_gate.py`, hàm `stress_degradation_drop`): bản lỗi đảo dấu thành `success_200ms - success_0ms`, làm độ tụt hiệu năng bị ghi âm thành cải thiện giả trên báo cáo stress độ trễ.

## 6. Đối chiếu dự đoán, giải thích và lộ trình khắc phục

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all`:
  - **Câu 1 (Đúng):** dự đoán rớt khung khác 0 % do tail latency; thực đo `v2_mean_latency_ms = 26.61 ms < 33.3 ms` nhưng `v2_frame_drop_rate = 11.67 %`.
  - **Câu 2 (Đúng):** `EgoMLP` đứng hạng 1 vòng hở (`ADE = 0.0315 m`) nhờ shortcut vận tốc, nhưng rớt xuống hạng 3 vòng kín với `11.67 %` va chạm (`score = 0.7392`).
  - **Câu 3 (Đúng):** phát lại cứng `replay` làm `SafeRule` bị xe sau đâm đuôi tới `58/60` lượt (`reactive` = `0/60`).
  - **Câu 4 (Đúng):** `0/30` chỉ cho cận trên 95 % bằng `9.50 %`, không thể kết luận `< 1 %`.
  - **Câu 5 (Lệch nhẹ thú vị và rất có ích về mặt trực giác):** ban đầu dự đoán DAgger `PercMLP_plus` có thể tăng nhẹ L2 vòng hở so với `PercMLP`; thực đo trên `data/my_data` cho thấy `PercMLP_plus` đạt `ADE = 0.6025 m`, thậm chí **thấp hơn** `PercMLP` (`0.8959 m`), nhưng vẫn kém xa `EgoMLP` (`0.0315 m`) và `ConstVel` (`0.2552 m`). Nguyên nhân thống kê/vật lý: `PercMLP` bị kẹp trần phanh `-0.68 m/s²` nên lệch mạnh ở các cửa sổ log có tình huống phanh, trong khi `PercMLP_plus` phục hồi khả năng phanh phù hợp hơn với hành vi người lái thật, song vẫn đứng sau nhóm shortcut quán tính (`EgoMLP`, `ConstVel`) ở vòng hở vì phần lớn cửa sổ log tự nhiên đi thẳng đều.
- Giải thích vì sao phát lại cứng (`replay`) có thể loại nhầm cả planner an toàn, và giới hạn lực phanh của `PercMLP` ảnh hưởng thế nào đến kết quả:
  - Khi xe phía sau chỉ lặp lại tốc độ cố định từ log lúc xe trước đi thẳng (`replay`), bất kỳ planner nào chủ động phanh sớm hợp lý trước người đi bộ (`SafeRule`) đều bị xe sau húc từ phía sau (`58/60` lượt va chạm đuôi giả), biến một planner an toàn (`0/60` va chạm dưới tác nhân `reactive`) thành "rất nguy hiểm" nếu dùng `replay`.
  - Ngược lại, `PercMLP` bị giới hạn trần phanh `-0.68 m/s²` do học bắt chước trên log êm ái: khi gặp cắt ngang sát với `v_init = 1.85 m/s`, gia tốc phanh tối đa `-0.68 m/s²` cần tới `1.85² / (2 × 0.68) ≈ 2.52 m` (chưa tính độ trễ) mới dừng được, dẫn đến va chạm `100 %` (`30/30` ô) trên lưới cắt ngang.
- Giải thích vì sao 90 đoạn log tự nhiên chỉ phủ chưa tới nửa miền vận hành, và ý nghĩa của số cặp bất đồng (`discordant_pairs`):
  - Log vận hành tự nhiên tập trung dày đặc ở dải chạy ổn định (khoảng hở rộng, tốc độ hành trình trung bình), bỏ trống `11/20` ô góc hẹp / tốc độ cao (`coverage_ratio = 45 %`), nên mọi ước lượng trung bình trên log đều đánh giá thiếu rủi ro ở biên vận hành.
  - `discordant_pairs = 10` (`v2_only = 9`, `v1_only = 1`) cho biết có đúng 10 kịch bản mà `v1` và `v2_staged_patch` cho kết quả trái ngược nhau trên cùng một seed/kịch bản: trong đó `v2_staged_patch` cứu được `9` ca mà `v1` trượt, nhưng vẫn có `1` ca mà `v1` đạt còn `v2_staged_patch` trượt. Việc khoanh vùng 10 cặp bất đồng này giúp kỹ sư mở đúng log ca suy giảm (`v1_only = 1`) để kiểm tra nguyên nhân gốc thay vì mò mẫm trên toàn bộ 60 kịch bản.
- Lộ trình khắc phục đề xuất trước lần phát hành tiếp theo:
  1. **Thu dữ liệu bổ sung theo lát cắt và biên trống:** bổ sung dữ liệu thu thập và mô phỏng cho lát cắt `day_occluded` (góc tường che khuất ban ngày — nơi `det-v2` gốc tụt `-8.4 điểm %` và là nút thắt #1 với Oracle gain `+0.35`) cùng `11` ô còn trống trong lưới miền vận hành (đặc biệt vùng `gap_cut ∈ [1.2, 2.0] m` ở tốc độ `1.8–2.1 m/s`).
  2. **Kiểm định tối ưu suy luận:** giữ bản nén/vá độ trễ của `det-v2` (đảm bảo `frame_drop_rate = 0.5 % <= 2 %`) và giữ lá chắn an toàn dự phòng (tương tự `shield_ttc_s = 1.1 s, shield_brake = 1.6 m/s²` hoặc bộ điều khiển thích nghi `safe_policy_action`).
  3. **Triển khai theo từng bước với chế độ bóng (*shadow mode*):** chạy `v2_staged_patch` song song ở chế độ bóng trên đội robot trong trường (chỉ ghi nhận lệnh dự đoán ngầm, chưa điều khiển cơ cấu chấp hành) để đối chiếu phân phối sai lệch lệnh và ca suýt va với `v1` thật trước khi mở khoá điều khiển toàn phần.
  4. **Theo dõi độ trễ truyền lệnh thực tế:** chỉ cần đặc biệt lo ngại khi tổng độ trễ truyền lệnh vượt vùng `0.3–0.4 s` (làm đường cong suy giảm bắt đầu tụt mạnh như đã kiểm chứng ở ST2), hoặc khi độ trễ đi kèm đường trơn ướt (`brake_eff` giảm) hay rớt khung cảm biến liên tiếp.
