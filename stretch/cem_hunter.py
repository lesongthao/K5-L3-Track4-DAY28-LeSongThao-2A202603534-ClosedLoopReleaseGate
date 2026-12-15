"""ST2 · Săn biên va chạm hiếm của PercMLP_plus bằng Cross-Entropy Method (CEM) trong ngân sách 120 lượt."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from lib import sim  # noqa: E402
from starter.scenarios import min_ttc  # noqa: E402


def _eval_candidate(v_init: float, gap_cut: float, extra_delay_s: float) -> dict:
    """Chạy 1 lượt mô phỏng PercMLP_plus và tính điểm nguy hiểm (âm = càng nguy hiểm / va chạm)."""
    sc = {"v_init": float(v_init), "t_cut": 2.0, "gap_cut": float(gap_cut), "v_lead": 0.05}
    ep = sim.run_episode("PercMLP_plus", sc, follower_mode="reactive", extra_delay_s=float(extra_delay_s))
    ttc = min_ttc(ep["gaps_m"], ep["ego_speeds"], ep["lead_speeds"])
    ttc_finite = 0.0 if ep["collided"] else (ttc if np.isfinite(ttc) else 5.0)
    is_failure = bool(ep["collided"]) or (ttc < 0.4)
    risk_loss = -10.0 if ep["collided"] else float(ttc_finite)
    return {
        "v_init": round(float(v_init), 4),
        "gap_cut": round(float(gap_cut), 4),
        "extra_delay_s": round(float(extra_delay_s), 4),
        "collided": bool(ep["collided"]),
        "min_ttc_s": round(float(ttc_finite), 4),
        "is_failure": is_failure,
        "risk_loss": float(risk_loss),
    }


def hunt_with_cem(
    bounds: dict[str, tuple[float, float]],
    budget: int = 120,
    n_gens: int = 4,
    elite_frac: float = 0.25,
    seed: int = 28,
) -> dict:
    """Tìm tổ hợp nguy hiểm bằng Cross-Entropy Method với đúng `budget` lượt gọi sim.run_episode."""
    rng = np.random.default_rng(seed)
    lows = np.array([bounds["v_init"][0], bounds["gap_cut"][0], bounds["extra_delay_s"][0]], dtype=float)
    highs = np.array([bounds["v_init"][1], bounds["gap_cut"][1], bounds["extra_delay_s"][1]], dtype=float)
    mu = 0.5 * (lows + highs)
    sigma = (highs - lows) / 3.0

    per_gen = budget // n_gens
    remainder = budget - per_gen * n_gens
    records: list[dict] = []

    for gen in range(n_gens):
        pop_size = per_gen + (1 if gen < remainder else 0)
        samples = rng.normal(loc=mu, scale=sigma, size=(pop_size, 3))
        samples = np.clip(samples, lows, highs)
        gen_records = [_eval_candidate(s[0], s[1], s[2]) for s in samples]
        records.extend(gen_records)

        losses = np.array([r["risk_loss"] for r in gen_records], dtype=float)
        n_elite = max(3, int(round(pop_size * elite_frac)))
        elite_idx = np.argsort(losses)[:n_elite]
        elites = samples[elite_idx]
        mu = 0.7 * np.mean(elites, axis=0) + 0.3 * mu
        sigma = np.maximum(0.7 * np.std(elites, axis=0) + 0.3 * sigma, (highs - lows) * 0.04)

    return _summarize_hunt("CEM", records)


def hunt_with_monte_carlo(
    bounds: dict[str, tuple[float, float]],
    budget: int = 120,
    seed: int = 28,
) -> dict:
    """Đối chứng lấy mẫu Monte Carlo ngẫu nhiên đều trên cùng không gian và ngân sách `budget`."""
    rng = np.random.default_rng(seed)
    v_arr = rng.uniform(bounds["v_init"][0], bounds["v_init"][1], size=budget)
    g_arr = rng.uniform(bounds["gap_cut"][0], bounds["gap_cut"][1], size=budget)
    d_arr = rng.uniform(bounds["extra_delay_s"][0], bounds["extra_delay_s"][1], size=budget)
    records = [_eval_candidate(v_arr[i], g_arr[i], d_arr[i]) for i in range(budget)]
    return _summarize_hunt("MonteCarlo", records)


def _summarize_hunt(method: str, records: list[dict]) -> dict:
    """Tổng hợp số ca lỗi, tỷ lệ phát hiện lỗi và mẫu nguy hiểm nhất."""
    n_evals = len(records)
    n_failures = sum(1 for r in records if r["is_failure"])
    n_collisions = sum(1 for r in records if r["collided"])
    best = min(records, key=lambda r: (r["risk_loss"], r["gap_cut"]))
    delays_fail = [r["extra_delay_s"] for r in records if r["is_failure"]]
    return {
        "method": method,
        "budget_evals": n_evals,
        "failures_found": n_failures,
        "collisions_found": n_collisions,
        "failure_discovery_rate": round(n_failures / max(1, n_evals), 4),
        "worst_case": best,
        "mean_failure_delay_s": round(float(np.mean(delays_fail)), 4) if delays_fail else None,
    }


def run_comparison() -> dict:
    """So sánh CEM và Monte Carlo ở dải trễ nhỏ [0, 0.2] s, vùng hiếm gap >= 1.15 m và dải trễ cao [0.4, 0.8] s."""
    suites = {
        "low_delay_0_to_0.2s_wide": {"v_init": (1.4, 2.2), "gap_cut": (0.8, 3.0), "extra_delay_s": (0.0, 0.2)},
        "rare_tail_gap_1.15_to_3.0m": {"v_init": (1.4, 2.2), "gap_cut": (1.15, 3.0), "extra_delay_s": (0.0, 0.2)},
        "extended_delay_0.4_to_0.8s": {"v_init": (1.4, 2.2), "gap_cut": (0.8, 3.0), "extra_delay_s": (0.4, 0.8)},
    }
    out = {}
    for name, bounds in suites.items():
        cem_res = hunt_with_cem(bounds, budget=120, seed=28)
        mc_res = hunt_with_monte_carlo(bounds, budget=120, seed=28)
        ratio = round(cem_res["failures_found"] / max(1, mc_res["failures_found"]), 2)
        out[name] = {"cem": cem_res, "monte_carlo": mc_res, "cem_over_mc_ratio": ratio}
    return out


if __name__ == "__main__":
    print(json.dumps(run_comparison(), indent=2, ensure_ascii=False))
