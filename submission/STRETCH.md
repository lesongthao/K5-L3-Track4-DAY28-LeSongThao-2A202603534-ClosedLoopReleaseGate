# Phần mở rộng (Stretch ST1 & ST2) · Lab Day 28 (`t4d28`)

- **MSHV:** `2A202603534`
- **Họ và tên:** Lê Sông Thao

## ST1 · Khoảng tin cậy Scene-Cluster Bootstrap (`stretch/cluster_bootstrap.py`)

Lệnh tái lập:

```bash
.venv\Scripts\python.exe stretch\cluster_bootstrap.py
```

So sánh độ rộng khoảng tin cậy 95 % (`n_boot = 1000`, `seed = 13`) trên 60 kịch bản gom thành 15 cụm cảnh (mỗi cụm 4 lượt chạy):

1. **Trên nhãn `cluster_id` gốc của `data/my_data/scenarios.npz`:**

| Cấu hình | Tỷ lệ thành công | Wilson 95 % (độ rộng) | Episode Bootstrap 95 % (độ rộng) | Scene-Cluster Bootstrap 95 % (độ rộng) | Tỷ lệ rộng (Cluster / Episode) |
|---|---|---|---|---|---|
| `v1` (`SafeRule`) | `0.8500` | `[0.7389, 0.9190]` (`0.1802`) | `[0.7500, 0.9333]` (`0.1833`) | `[0.7500, 0.9333]` (`0.1833`) | `1.000x` |
| `v2_monolith` (`PercMLP`) | `0.5333` | `[0.4089, 0.6537]` (`0.2448`) | `[0.4000, 0.6500]` (`0.2500`) | `[0.4000, 0.6667]` (`0.2667`) | `1.067x` |
| `v2_staged_patch` (`PercMLP_plus`) | `0.9833` | `[0.9114, 0.9971]` (`0.0856`) | `[0.9500, 1.0000]` (`0.0500`) | `[0.9500, 1.0000]` (`0.0500`) | `1.000x` |

2. **Khi gom 60 kịch bản thành 15 đoạn phố liên tiếp theo mức độ khắc nghiệt (mô phỏng các cửa sổ lấy từ cùng đoạn phố 10 s có tương quan nội cụm):**

| Cấu hình | Episode Bootstrap 95 % (độ rộng) | Scene-Cluster Bootstrap 95 % (độ rộng) | Tỷ lệ rộng (Cluster / Episode) |
|---|---|---|---|
| `v1` (`SafeRule`) | `[0.7500, 0.9333]` (`0.1833`) | `[0.7500, 0.9500]` (`0.2000`) | `1.091x` |
| `v2_monolith` (`PercMLP`) | `[0.4000, 0.6667]` (`0.2667`) | `[0.3833, 0.6833]` (`0.3000`) | `1.125x` |
| `v2_staged_patch` (`PercMLP_plus`) | `[0.9500, 1.0000]` (`0.0500`) | `[0.9500, 1.0000]` (`0.0500`) | `1.000x` |

**Kết luận ST1:** Khi các cửa sổ/lượt chạy trong cùng một đoạn phố có tương quan nội cụm dương (lỗi tập trung ở các cảnh khó giống nhau), lấy mẫu lại ở mức từng lượt độc lập (*episode bootstrap*) và công thức Wilson cho khoảng tin cậy hẹp hơn thực tế; *scene-cluster bootstrap* mở rộng độ rộng khoảng tin cậy tới `+6.7 %` đến `+12.5 %` (và lên tới `> 2x` ở ca cực đoan như kiểm thử `tests/test_cp4_diagnosis.py`), phản ánh đúng số bậc tự do hiệu dụng ở cấp độ cảnh. Với `v2_staged_patch` đạt `59/60` lượt thành công (chỉ 1 lượt lỗi), phân phối gần bão hoà tại `1.0` nên khoảng bootstrap của cả hai cách đều hẹp ở `[0.95, 1.00]`.

---

## ST2 · Săn biên va chạm hiếm bằng Cross-Entropy Method (`stretch/cem_hunter.py`)

Lệnh tái lập:

```bash
.venv\Scripts\python.exe stretch\cem_hunter.py
```

Với ngân sách cố định `120` lượt gọi `lib.sim.run_episode` cho `PercMLP_plus` (CEM chạy 4 thế hệ × 30 mẫu, giữ 25 % mẫu ưu tú cập nhật phân phối Gaussian; đối chứng bằng Monte Carlo ngẫu nhiên đều 120 mẫu), định nghĩa sự kiện lỗi là `collided == True` hoặc `min_ttc < 0.4 s`:

| Miền tìm kiếm `(v_init, gap_cut, extra_delay_s)` | CEM lỗi tìm thấy (`tỷ lệ`) | CEM số va chạm | Monte Carlo lỗi tìm thấy (`tỷ lệ`) | MC số va chạm | Hiệu suất CEM / MC |
|---|---|---|---|---|---|
| Dải trễ chuẩn: `v∈[1.4, 2.2]`, `gap∈[0.8, 3.0]`, `delay∈[0.0, 0.2] s` | **53 / 120** (`44.17 %`) | 21 | 17 / 120 (`14.17 %`) | 7 | **3.12×** |
| Dải đuôi hiếm: `v∈[1.4, 2.2]`, `gap∈[1.15, 3.0]`, `delay∈[0.0, 0.2] s` | **7 / 120** (`5.83 %`) | 0 | 6 / 120 (`5.00 %`) | 0 | **1.17×** |
| Dải trễ mở rộng: `v∈[1.4, 2.2]`, `gap∈[0.8, 3.0]`, `delay∈[0.4, 0.8] s` | **106 / 120** (`88.33 %`) | 90 | 73 / 120 (`60.83 %`) | 46 | **1.45×** |

**Kết luận trung thực ST2:**
- Trên dải chuẩn `extra_delay_s ∈ [0.0, 0.2] s`, CEM hội tụ nhanh về góc nguy hiểm (`v_init ≈ 2.14 m/s`, `gap_cut = 0.80 m`) nên tìm được số ca lỗi và số ca va chạm nhiều gấp **3.12×** Monte Carlo cùng ngân sách 120 lượt.
- Độ trễ trung bình của các ca lỗi trong dải `[0.0, 0.2] s` là `0.1092 s` (gần trung điểm `0.10 s`), cho thấy trong dải `≤ 0.2 s` yếu tố chi phối sự thất bại của `PercMLP_plus` là tổ hợp `(v_init cao, gap_cut cực sát < 1.2 m)`, còn ảnh hưởng của `extra_delay_s` gần như bão hoà/phẳng.
- Khi mở rộng trục trễ lên `0.4–0.8 s`, độ trễ bắt đầu cộng dồn mạnh vào quãng đường phản ứng trễ làm số ca va chạm tăng vọt lên `90/120` (CEM) và `46/120` (Monte Carlo).
