"""CP2 · Vòng hở (Open-Loop) so với Vòng kín (Closed-Loop) và hiện tượng đảo ngược bảng xếp hạng."""
from __future__ import annotations

import numpy as np


def closed_loop_score(episode: dict) -> float:
    """Tính điểm lái vòng kín của một lượt chạy theo quy tắc tiến độ nhân hệ số phạt.

    Va chạm bị nhân hệ số 0 (trả về 0.0); lượt không va chạm lấy tiến độ nhân luỹ thừa các mức phạt.
    """
    if bool(episode.get("collided", False)):
        return 0.0
    prog = float(np.clip(episode.get("progress", 0.0), 0.0, 1.0))
    stop_v = int(episode.get("stop_line_violations", 0))
    near_m = int(episode.get("near_misses", 0))
    hard_b = int(episode.get("hard_brakes", 0))
    penalty = (0.7 ** stop_v) * (0.8 ** near_m) * (0.9 ** hard_b)
    return float(prog * penalty)


def open_loop_ade(pred_trajs: np.ndarray, gt_trajs: np.ndarray) -> float:
    """Tính sai số dịch chuyển trung bình vòng hở (L2 / ADE) qua N cửa sổ và H mốc thời gian.

    Hỗ trợ quỹ đạo 1 chiều dạng `(N, H)` và quỹ đạo nhiều chiều dạng `(N, H, D)`.
    """
    pred = np.asarray(pred_trajs, dtype=float)
    gt = np.asarray(gt_trajs, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError(f"Kích thước quỹ đạo không khớp: pred={pred.shape}, gt={gt.shape}")
    if pred.size == 0:
        return 0.0

    diff = pred - gt
    if pred.ndim >= 3:
        errors = np.linalg.norm(diff, axis=-1)
    else:
        errors = np.abs(diff)
    return float(np.mean(errors))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Gán hạng 1..K theo giá trị tăng dần (xử lý giá trị trùng bằng hạng trung bình)."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(values[order[j + 1]] - values[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def rank_reversal_summary(
    open_loop_l2: dict[str, float],
    closed_loop_scores: dict[str, float],
) -> dict:
    """Đối chiếu bảng xếp hạng vòng hở (L2 nhỏ nhất = hạng 1) với vòng kín (điểm lớn nhất = hạng 1).

    Trả về xếp hạng hai chiều, người chiến thắng từng chế độ, cờ đảo ngược và hệ số Spearman.
    """
    planners = sorted(set(open_loop_l2) & set(closed_loop_scores))
    if not planners:
        raise ValueError("Cần ít nhất một planner chung giữa vòng hở và vòng kín")

    ol_ranking = sorted(planners, key=lambda name: (float(open_loop_l2[name]), name))
    cl_ranking = sorted(planners, key=lambda name: (-float(closed_loop_scores[name]), name))

    if len(planners) < 2:
        spearman = 0.0
    else:
        ol_vals = np.array([float(open_loop_l2[name]) for name in planners], dtype=float)
        cl_vals = np.array([float(closed_loop_scores[name]) for name in planners], dtype=float)
        r_ol = _average_ranks(ol_vals)
        # Đảo dấu điểm vòng kín để hạng 1 ứng với điểm lớn nhất (cùng chiều tốt nhất = hạng 1)
        r_cl = _average_ranks(-cl_vals)
        if np.std(r_ol) <= 1e-12 or np.std(r_cl) <= 1e-12:
            spearman = 0.0
        else:
            spearman = float(np.clip(np.corrcoef(r_ol, r_cl)[0, 1], -1.0, 1.0))

    return {
        "open_loop_ranking": ol_ranking,
        "closed_loop_ranking": cl_ranking,
        "open_loop_winner": ol_ranking[0],
        "closed_loop_winner": cl_ranking[0],
        "winner_reversed": ol_ranking[0] != cl_ranking[0],
        "spearman_goodness_corr": spearman,
    }
