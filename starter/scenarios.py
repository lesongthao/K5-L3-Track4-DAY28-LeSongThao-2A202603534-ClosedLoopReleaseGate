"""CP3 · Chỉ số nguy hiểm TTC, độ bao phủ ô miền vận hành (Coverage) và tác nhân phản ứng (Reactive Agents)."""
from __future__ import annotations

import numpy as np


def min_ttc(gaps_m: np.ndarray, ego_speeds: np.ndarray, lead_speeds: np.ndarray) -> float:
    """Tính thời gian đến va chạm nhỏ nhất (minimum Time-To-Collision, giây) dọc theo một lượt chạy.

    Trả `inf` nếu mảng rỗng hoặc không tiến lại gần; trả `0.0` nếu bất kỳ thời điểm nào `gaps_m <= 0.0`.
    """
    gaps = np.asarray(gaps_m, dtype=float).ravel()
    ego = np.asarray(ego_speeds, dtype=float).ravel()
    lead = np.asarray(lead_speeds, dtype=float).ravel()
    if gaps.size == 0 or ego.size == 0 or lead.size == 0:
        return float("inf")
    if not (gaps.shape == ego.shape == lead.shape):
        raise ValueError("Các mảng gaps_m, ego_speeds, lead_speeds phải cùng độ dài")
    if bool(np.any(gaps <= 0.0)):
        return 0.0

    v_close = ego - lead
    approaching = v_close > 1e-6
    if not bool(np.any(approaching)):
        return float("inf")
    return float(np.min(gaps[approaching] / v_close[approaching]))


def scenario_grid_coverage(
    log_params: np.ndarray,
    gap_bins: np.ndarray,
    speed_bins: np.ndarray,
) -> dict:
    """Đo độ bao phủ miền vận hành theo số ô tham số có dữ liệu, không đếm tổng số đoạn log.

    Dùng quy ước `np.histogram2d` để phân bố các cặp `(gap_m, speed_mps)` vào lưới G x S.
    """
    g_bins = np.asarray(gap_bins, dtype=float)
    s_bins = np.asarray(speed_bins, dtype=float)
    total_cells = max(0, (len(g_bins) - 1) * (len(s_bins) - 1))
    pts = np.asarray(log_params, dtype=float)

    if total_cells == 0 or pts.size == 0:
        return {
            "total_cells": int(total_cells),
            "covered_cells": 0,
            "empty_cells": int(total_cells),
            "coverage_ratio": 0.0,
        }

    pts = pts.reshape(-1, 2)
    hist, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=[g_bins, s_bins])
    covered_cells = int(np.sum(hist > 0))
    empty_cells = int(total_cells - covered_cells)
    return {
        "total_cells": int(total_cells),
        "covered_cells": covered_cells,
        "empty_cells": empty_cells,
        "coverage_ratio": float(covered_cells / total_cells),
    }


def compare_agent_modes(replay_episodes: list[dict], reactive_episodes: list[dict]) -> dict:
    """So sánh kết luận vòng kín khi xe/người phía sau phát lại cứng (replay) so với biết phản ứng (reactive)."""
    if len(replay_episodes) != len(reactive_episodes):
        raise ValueError("Hai danh sách lượt chạy replay và reactive phải cùng số lượng")

    rep_total = sum(1 for ep in replay_episodes if bool(ep.get("collided", False)))
    rep_rear = sum(1 for ep in replay_episodes if bool(ep.get("rear_collision", False)))
    rea_total = sum(1 for ep in reactive_episodes if bool(ep.get("collided", False)))
    rea_rear = sum(1 for ep in reactive_episodes if bool(ep.get("rear_collision", False)))
    return {
        "n_episodes": len(replay_episodes),
        "replay_total_collisions": rep_total,
        "replay_rear_collisions": rep_rear,
        "reactive_total_collisions": rea_total,
        "reactive_rear_collisions": rea_rear,
        "false_rear_collisions_removed": rep_rear - rea_rear,
    }


def find_failure_boundary(
    planner: str,
    gaps_grid: np.ndarray,
    delays_ms: np.ndarray,
    run_episode_fn,
) -> dict:
    """Quét lưới kịch bản 2 chiều `(delay_ms × gap_cut)` trực tiếp trên trình mô phỏng để tìm biên an toàn.

    Với mỗi mức trễ, `gap_crit` là khoảng hở nhỏ nhất mà mọi ô có khoảng hở lớn hơn hoặc bằng nó đều không va chạm.
    """
    gaps = np.asarray(gaps_grid, dtype=float)
    delays = np.asarray(delays_ms, dtype=float)
    crash_matrix = np.zeros((len(delays), len(gaps)), dtype=float)
    order = np.argsort(gaps, kind="mergesort")

    critical_gaps: list[float] = []
    for i, d_ms in enumerate(delays):
        for j, g in enumerate(gaps):
            sc = {"v_init": 1.85, "t_cut": 2.0, "gap_cut": float(g), "v_lead": 0.05}
            ep = run_episode_fn(planner, sc, extra_delay_s=float(d_ms) / 1000.0)
            crash_matrix[i, j] = 1.0 if bool(ep.get("collided", False)) else 0.0

        # Tìm vị trí va chạm xa nhất theo trục gap tăng dần để đảm bảo đuôi bên phải sạch hoàn toàn
        sorted_crashes = crash_matrix[i, order]
        crash_indices = np.flatnonzero(sorted_crashes > 0.5)
        if crash_indices.size == 0:
            critical_gaps.append(float(gaps[order[0]]) if gaps.size > 0 else float("inf"))
        else:
            last_crash_pos = int(crash_indices[-1])
            if last_crash_pos + 1 >= len(order):
                critical_gaps.append(float("inf"))
            else:
                critical_gaps.append(float(gaps[order[last_crash_pos + 1]]))

    crash_rate = float(np.mean(crash_matrix)) if crash_matrix.size > 0 else 0.0
    return {
        "crash_matrix": crash_matrix,
        "crash_rate": crash_rate,
        "critical_gaps": critical_gaps,
    }
