"""CP1 · Phát lại nhật ký (Log Replay): thẻ kê khai, so khớp có dung sai, trễ thời gian thực và kiểm toán lát cắt."""
from __future__ import annotations

import numpy as np

REQUIRED_MANIFEST_KEYS = ("run_id", "log_sha256", "code_commit", "model_sha256", "calib_id", "seed")


def realtime_drop_rate(latencies_ms: np.ndarray, budget_ms: float = 33.3) -> float:
    """Tính tỷ lệ khung hình bị rớt (vượt ngân sách chu kỳ thời gian thực, mặc định 33.3 ms ở 30 Hz).

    Đánh giá từng khung thay vì gộp trung bình toàn đoạn để không che khuất phần đuôi trễ cao.
    """
    lat = np.asarray(latencies_ms, dtype=float).ravel()
    if lat.size == 0:
        return 0.0
    return float(np.mean(lat > float(budget_ms)))


def validate_manifest(manifest: dict) -> dict:
    """Kiểm tra thẻ kê khai lần chạy (run manifest) có đủ 6 trường bắt buộc trong REQUIRED_MANIFEST_KEYS.

    Một trường được coi là thiếu nếu không có trong `manifest`, có giá trị `None`, hoặc là chuỗi rỗng sau `.strip()`.
    Trả về `{"valid": bool, "missing": list[str]}` (danh sách `missing` giữ đúng thứ tự trong REQUIRED_MANIFEST_KEYS).
    """
    missing: list[str] = []
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            missing.append(key)
            continue
        val = manifest[key]
        if val is None or (isinstance(val, str) and not val.strip()):
            missing.append(key)
    return {"valid": len(missing) == 0, "missing": missing}


def compare_replay_outputs(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    atol: float = 1e-4,
) -> dict:
    """So khớp hai lần phát lại cùng nhật ký có dung sai số thực `atol`.

    Trả về dict gồm `within_tol`, `max_abs_diff` và `mismatch_ratio`; ném `ValueError` nếu lệch kích thước.
    """
    ref = np.asarray(ref_scores, dtype=float)
    new = np.asarray(new_scores, dtype=float)
    if ref.shape != new.shape:
        raise ValueError(f"Kích thước không khớp: ref={ref.shape}, new={new.shape}")
    if ref.size == 0:
        return {"within_tol": True, "max_abs_diff": 0.0, "mismatch_ratio": 0.0}

    diffs = np.abs(new - ref)
    mismatches = diffs > float(atol)
    return {
        "within_tol": not bool(np.any(mismatches)),
        "max_abs_diff": float(np.max(diffs)),
        "mismatch_ratio": float(np.mean(mismatches)),
    }


def perception_slice_diff(
    v1_recalls: dict[str, float],
    v2_recalls: dict[str, float],
    max_regression: float = 0.02,
) -> dict:
    """So sánh Recall từng lát cắt khi chỉ đổi khối nhận thức trên kho log phát lại.

    Trả về `deltas`, `min_delta`, `regressed_slices` (sắp xếp theo chữ cái) và `mean_delta`.
    """
    common_keys = sorted(set(v1_recalls) & set(v2_recalls))
    if not common_keys:
        return {"deltas": {}, "min_delta": 0.0, "regressed_slices": [], "mean_delta": 0.0}

    deltas = {k: float(v2_recalls[k]) - float(v1_recalls[k]) for k in common_keys}
    # Tránh sai số dấu phẩy động ở biên bằng đúng -max_regression (ví dụ 0.80 - 0.82)
    threshold = -float(max_regression) - 1e-12
    regressed = sorted(k for k, delta in deltas.items() if delta < threshold)
    values = list(deltas.values())
    return {
        "deltas": deltas,
        "min_delta": float(min(values)),
        "regressed_slices": regressed,
        "mean_delta": float(sum(values) / len(values)),
    }
