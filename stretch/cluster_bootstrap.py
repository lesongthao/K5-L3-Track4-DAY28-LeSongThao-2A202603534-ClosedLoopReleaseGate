"""ST1 · So sánh khoảng tin cậy 95 % giữa Episode Bootstrap, Wilson CI và Scene-Cluster Bootstrap."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from lib import sim  # noqa: E402
from lib.io import load_pack  # noqa: E402
from starter.diagnosis import scene_cluster_bootstrap_ci, wilson_interval  # noqa: E402


def episode_bootstrap_ci(
    ep_success: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Ước lượng khoảng tin cậy bootstrap giả định các lượt chạy/khung độc lập (i.i.d.)."""
    ep = np.asarray(ep_success, dtype=float).ravel()
    if ep.size == 0 or n_boot <= 0:
        raise ValueError("ep_success hoặc n_boot không hợp lệ")
    rng = np.random.default_rng(seed)
    n_items = ep.size
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = rng.choice(ep, size=n_items, replace=True)
        boot_means[b] = float(np.mean(sample))
    return (
        float(np.percentile(boot_means, 100.0 * (alpha / 2.0))),
        float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0))),
    )


def _compare_one(passes: np.ndarray, cluster_ids: np.ndarray, n_boot: int) -> dict:
    """Tính Wilson CI, Episode Bootstrap CI và Scene-Cluster Bootstrap CI cho một mảng kết quả."""
    n_sc = len(passes)
    w_lo, w_hi = wilson_interval(int(np.sum(passes)), n_sc)
    ep_lo, ep_hi = episode_bootstrap_ci(passes, n_boot=n_boot, seed=13)
    cl_lo, cl_hi = scene_cluster_bootstrap_ci(passes, cluster_ids, n_boot=n_boot, seed=13)
    ep_w = ep_hi - ep_lo
    cl_w = cl_hi - cl_lo
    return {
        "n_episodes": n_sc,
        "n_clusters": int(len(np.unique(cluster_ids))),
        "success_rate": round(float(np.mean(passes)), 4),
        "wilson_95": [round(w_lo, 4), round(w_hi, 4)],
        "wilson_width": round(w_hi - w_lo, 4),
        "episode_boot_95": [round(ep_lo, 4), round(ep_hi, 4)],
        "episode_boot_width": round(ep_w, 4),
        "cluster_boot_95": [round(cl_lo, 4), round(cl_hi, 4)],
        "cluster_boot_width": round(cl_w, 4),
        "width_ratio_cluster_over_episode": round(cl_w / ep_w, 3) if ep_w > 1e-9 else 1.0,
    }


def evaluate_cluster_vs_episode_ci(data_dir: Path | None = None, n_boot: int = 1000) -> dict:
    """Đối chiếu CI trên 15 cụm cảnh gốc của dữ liệu và trên 15 đoạn phố có tương quan cửa sổ liên tiếp."""
    pack = load_pack(data_dir or (LAB_ROOT / "data" / "my_data"))
    S = pack.scenarios
    n_sc = len(S["v_init"])
    raw_cids = np.asarray(S["cluster_id"]).ravel()
    if len(np.unique(raw_cids)) != 15 and n_sc % 15 == 0:
        raw_cids = np.repeat(np.arange(15), n_sc // 15)

    sc_list = [
        {
            "v_init": float(S["v_init"][i]),
            "t_cut": float(S["t_cut"][i]),
            "gap_cut": float(S["gap_cut"][i]),
            "v_lead": float(S["v_lead"][i]),
            "gap_rear": float(S["gap_rear"][i]),
        }
        for i in range(n_sc)
    ]

    configs = {
        "v1_SafeRule": ("SafeRule", S["v1_delay"], S["v1_missed"]),
        "v2_monolith_PercMLP": ("PercMLP", S["v2_delay"], S["v2_missed"]),
        "v2_staged_patch_PercMLP_plus": ("PercMLP_plus", S["v2_patched_delay"], S["v2_patched_missed"]),
    }

    raw_cluster_res: dict[str, dict] = {}
    correlated_scene_res: dict[str, dict] = {}
    # Nhóm 60 kịch bản thành 15 đoạn cảnh theo mức độ khắc nghiệt (4 cửa sổ liên tiếp mỗi đoạn phố)
    severity_order = np.argsort(np.asarray(S["gap_cut"]) - 0.5 * np.asarray(S["v_init"]))
    seq_cids = np.repeat(np.arange(15), max(1, n_sc // 15))[:n_sc]

    for label, (planner, d_arr, m_arr) in configs.items():
        passes = np.array([
            sim.run_episode(
                planner,
                sc_list[i],
                det_detect_delay_s=float(d_arr[i]),
                det_missed=bool(m_arr[i]),
            )["success"]
            for i in range(n_sc)
        ], dtype=float)
        raw_cluster_res[label] = _compare_one(passes, raw_cids, n_boot)
        correlated_scene_res[label] = _compare_one(passes[severity_order], seq_cids, n_boot)

    return {
        "mshv": pack.meta.get("mshv"),
        "n_boot": n_boot,
        "dataset_cluster_id": raw_cluster_res,
        "correlated_15_street_segments": correlated_scene_res,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_cluster_vs_episode_ci(), indent=2, ensure_ascii=False))
