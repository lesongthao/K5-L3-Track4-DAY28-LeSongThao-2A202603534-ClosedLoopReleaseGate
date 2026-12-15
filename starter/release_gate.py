"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

from functools import cmp_to_key
import math
import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị dương nghĩa là hiệu năng bị tụt khi độ trễ tăng (`success_0ms - success_200ms`).
    """
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo.

    Ưu tiên kiểm tra điều kiện chặn khẩn cấp ROLLBACK trước, sau đó mới xét PROMOTE hoặc HOLD.
    """
    eps = 1e-12
    rules = {
        "R1_replay_reproducible": bool(evidence["manifest_valid"]) and bool(evidence["replay_within_tol"]),
        "R2_realtime_latency": float(evidence["frame_drop_rate"]) <= float(thresholds["max_frame_drop_rate"]) + eps,
        "R3_slice_non_regression": float(evidence["min_slice_delta"]) >= -float(thresholds["max_slice_regression"]) - eps,
        "R4_closed_loop_wilson": float(evidence["closed_loop_wilson_low"]) >= float(thresholds["min_wilson_low"]) - eps,
        "R5_scenario_grid_safety": float(evidence["reactive_grid_crash_rate"]) <= float(thresholds["max_grid_crash_rate"]) + eps,
        "R6_latency_robustness": float(evidence["stress_200ms_success"]) >= float(thresholds["min_stress_200ms_success"]) - eps,
    }
    failed_rules = [rule_name for rule_name, passed in rules.items() if not passed]
    passed_all = len(failed_rules) == 0

    is_rollback = (
        float(evidence["min_slice_delta"]) < float(thresholds["rollback_slice_delta"]) - eps
        or float(evidence["reactive_grid_crash_rate"]) > float(thresholds["rollback_crash_rate"]) + eps
    )
    if is_rollback:
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"

    return {
        "passed_all": passed_all,
        "rules": rules,
        "failed_rules": failed_rules,
        "decision": decision,
    }


def _compare_promoted(a: tuple[str, float], b: tuple[str, float]) -> int:
    """Ưu tiên cận dưới Wilson cao hơn; nếu hoà trong 1e-12 thì chọn tên đứng trước theo chữ cái."""
    if abs(a[1] - b[1]) <= 1e-12:
        return -1 if a[0] < b[0] else (1 if a[0] > b[0] else 0)
    return -1 if a[1] > b[1] else 1


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên.

    Nếu không có ứng viên nào đạt PROMOTE, giữ nguyên bản đang chạy (`keep_v1`, `HOLD_ALL`).
    """
    promoted: list[str] = []
    blocked: list[str] = []
    for name, report in candidate_reports.items():
        if report["gate"]["decision"] == "PROMOTE":
            promoted.append(name)
        else:
            blocked.append(name)

    if promoted:
        scored = [(name, float(candidate_reports[name]["closed_loop_wilson_low"])) for name in promoted]
        best_name = sorted(scored, key=cmp_to_key(_compare_promoted))[0][0]
        return {
            "selected_candidate": best_name,
            "action": "PROMOTE",
            "promoted_candidates": promoted,
            "blocked_candidates": blocked,
        }

    return {
        "selected_candidate": "keep_v1",
        "action": "HOLD_ALL",
        "promoted_candidates": [],
        "blocked_candidates": blocked,
    }


def _shield_episode_score(episode: dict) -> float:
    """Tính điểm tối ưu hoá lá chắn an toàn cho một lượt chạy."""
    if bool(episode.get("collided", False)):
        return 0.0
    prog = float(np.clip(episode.get("progress", 0.0), 0.0, 1.0))
    near_m = int(episode.get("near_misses", 0))
    hard_b = int(episode.get("hard_brakes", 0))
    return float(prog * (0.8 ** near_m) * (0.9 ** hard_b))


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP`."""
    ttc_grid = (0.8, 1.1, 1.4, 1.8, 2.4)
    brake_grid = (1.6, 2.0, 2.3)

    best_ttc = ttc_grid[0]
    best_brake = brake_grid[0]
    best_crash = float("inf")
    best_score = -float("inf")

    for ttc in ttc_grid:
        for brake in brake_grid:
            eps = [
                run_episode_fn(
                    "PercMLP",
                    sc,
                    follower_mode="reactive",
                    shield_ttc_s=float(ttc),
                    shield_brake=float(brake),
                )
                for sc in tuning_scenarios
            ]
            n_eps = max(1, len(eps))
            crash_rate = sum(1 for ep in eps if bool(ep.get("collided", False))) / float(n_eps)
            mean_score = sum(_shield_episode_score(ep) for ep in eps) / float(n_eps)

            # Ưu tiên tối thiểu hoá tỷ lệ va chạm trước, sau đó mới tối đa hoá điểm lái trung bình
            better_crash = crash_rate < best_crash - 1e-9
            tie_crash_better_score = abs(crash_rate - best_crash) <= 1e-9 and mean_score > best_score + 1e-9
            if better_crash or tie_crash_better_score:
                best_ttc = float(ttc)
                best_brake = float(brake)
                best_crash = float(crash_rate)
                best_score = float(mean_score)

    return {
        "shield_ttc_s": best_ttc,
        "shield_brake": best_brake,
        "tuning_collision_rate": best_crash,
        "tuning_mean_score": best_score,
    }


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ] Bộ điều khiển vòng kín thích nghi theo vật lý, độ trễ, tuổi khung và độ bám đường."""
    v_ego = max(0.0, float(obs["v_ego"]))
    v_cruise = max(0.2, float(obs.get("v_cruise", 1.65)))
    age_s = max(0.0, float(obs.get("obs_age_s", 0.0)))
    delay_s = max(0.0, float(obs.get("est_delay_s", 0.10)))
    road_wet = bool(obs.get("road_wet", False))
    obs_gap = obs.get("obs_gap")

    if obs_gap is None:
        # Đường trống: duy trì tiến độ cao nhưng tiết chế nhẹ khi đường ướt kèm trễ truyền lệnh lớn
        v_free = min(v_cruise, 1.75) if (road_wet and delay_s >= 0.22) else v_cruise
        return float(np.clip(2.0 * (v_free - v_ego), -1.2, 1.0))

    gap = max(0.02, float(obs_gap))
    v_lead = max(0.0, float(obs["obs_v_lead"] if obs.get("obs_v_lead") is not None else 0.0))

    # Dự phòng hao hụt khoảng hở do độ trễ thực thi, tuổi khung khi rớt khung và nhiễu đo
    v_close = max(0.0, v_ego - v_lead)
    lead_horizon = delay_s + 0.05
    age_margin = (0.65 * v_ego + 0.35 * v_close) * age_s
    gap_eff = max(0.02, gap - v_close * lead_horizon - age_margin - 0.05)

    # Giảm giả định vận tốc vật cản khi tiến lại gần để tránh near-miss nếu vật cản dừng đột ngột
    v_lead_cons = v_lead * (0.45 if gap < 2.2 else 0.75)
    b_design = 0.72 if road_wet else 1.35
    b_emerg = 1.05 if road_wet else 1.88
    ttc_safe_s = 1.35 if road_wet else 1.02

    v_allow_ttc = v_lead_cons + max(0.0, gap_eff - 0.22) / ttc_safe_s
    v_allow_kin = v_lead_cons + math.sqrt(2.0 * b_design * max(0.0, gap_eff - 0.32))
    v_allow_stop = 0.25 * v_lead + math.sqrt(2.0 * b_emerg * max(0.0, gap_eff - 0.16))
    v_target = min(v_cruise, v_allow_ttc, v_allow_kin, v_allow_stop)

    # Dùng hệ số phản ứng nhanh hơn khi cần giảm tốc; khuếch đại lệnh âm khi đường ướt
    err = v_target - v_ego
    a_cmd = (2.35 if err < 0.0 else 1.75) * err
    if road_wet and a_cmd < 0.0:
        a_cmd *= 1.85

    if v_close > 1e-4:
        req_decel_rel = (v_close ** 2) / (2.0 * max(gap_eff - 0.16, 0.06))
        req_decel_abs = (v_ego ** 2) / (2.0 * max(gap_eff - 0.10, 0.06))
        req_decel = max(req_decel_rel, 0.75 * req_decel_abs if gap < 1.8 else 0.0)
        ttc_eff = gap_eff / v_close
        if ttc_eff < ttc_safe_s:
            a_req = -req_decel * (1.85 if road_wet else 1.05)
            a_cmd = min(a_cmd, a_req)

    # Trên đường khô, chỉ cho phép vượt ngưỡng -1.95 (gây hard_brake) khi phanh -1.90 không đủ dừng kịp
    if not road_wet:
        stop_dist_190 = v_close * (delay_s + 0.05) + (v_close ** 2) / (2.0 * 1.85)
        if gap > 0.18 and (gap > stop_dist_190 + 0.06 or v_close <= 0.65):
            a_cmd = max(a_cmd, -1.90)

    return float(np.clip(a_cmd, -2.4, 1.0))
