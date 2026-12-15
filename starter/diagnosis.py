"""CP4 · Đếm thành công đúng thống kê (Wilson CI, Quy tắc 3/N, Chạy cặp) và Chẩn đoán nút thắt (Oracle Substitution)."""
from __future__ import annotations

from functools import cmp_to_key
import math
import numpy as np


def rule_of_three_upper_bound(n_runs: int, alpha: float = 0.05) -> float:
    """Cận trên tin cậy (1 - alpha) của xác suất va chạm khi chạy `n_runs` lượt độc lập đều KHÔNG va chạm.

    Dùng công thức chính xác theo phân phối nhị thức `1 - alpha ** (1 / n_runs)`.
    """
    if n_runs <= 0:
        raise ValueError("n_runs phải nguyên dương")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha phải nằm trong khoảng (0, 1)")
    return float(1.0 - (float(alpha) ** (1.0 / int(n_runs))))


def wilson_interval(k_success: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson cho tỷ lệ thành công `k_success / n_total`."""
    if n_total <= 0:
        raise ValueError("n_total phải nguyên dương")
    if k_success < 0 or k_success > n_total:
        raise ValueError("k_success phải nằm trong [0, n_total]")

    p_hat = float(k_success) / float(n_total)
    z2 = float(z) ** 2
    denom = 1.0 + z2 / float(n_total)
    center = (p_hat + z2 / (2.0 * float(n_total))) / denom
    half = (float(z) / denom) * math.sqrt(
        p_hat * (1.0 - p_hat) / float(n_total) + z2 / (4.0 * float(n_total) ** 2)
    )
    return (max(0.0, center - half), min(1.0, center + half))


def paired_rollout_diff(v1_pass: np.ndarray, v2_pass: np.ndarray) -> dict:
    """Lập bảng đối chiếu 2×2 khi chạy v1 và v2 trên đúng cùng N kịch bản/seed."""
    v1 = np.asarray(v1_pass, dtype=bool).ravel()
    v2 = np.asarray(v2_pass, dtype=bool).ravel()
    if v1.shape != v2.shape:
        raise ValueError("v1_pass và v2_pass phải có cùng số lượng phần tử")

    n_pairs = int(v1.size)
    both_pass = int(np.sum(v1 & v2))
    v1_only = int(np.sum(v1 & (~v2)))
    v2_only = int(np.sum((~v1) & v2))
    both_fail = int(np.sum((~v1) & (~v2)))
    discordant = v1_only + v2_only
    net_gain = float((v2_only - v1_only) / n_pairs) if n_pairs > 0 else 0.0
    return {
        "n_pairs": n_pairs,
        "both_pass": both_pass,
        "v1_only": v1_only,
        "v2_only": v2_only,
        "both_fail": both_fail,
        "discordant_pairs": discordant,
        "net_gain_rate": net_gain,
    }


def _compare_gain_items(a: tuple[str, float], b: tuple[str, float]) -> int:
    """So sánh giảm dần theo mức tăng, hoà trong 1e-12 thì ưu tiên tên đứng trước theo bảng chữ cái."""
    if abs(a[1] - b[1]) <= 1e-12:
        return -1 if a[0] < b[0] else (1 if a[0] > b[0] else 0)
    return -1 if a[1] > b[1] else 1


def oracle_bottleneck_attribution(base_rate: float, oracle_rates: dict[str, float]) -> dict:
    """Tìm nút thắt cổ chai lớn nhất bằng phép thay thế từng khối bằng đáp án chuẩn (Oracle Substitution)."""
    if not oracle_rates:
        raise ValueError("oracle_rates không được rỗng")

    raw_items = [(str(name), float(rate) - float(base_rate)) for name, rate in oracle_rates.items()]
    sorted_items = sorted(raw_items, key=cmp_to_key(_compare_gain_items))
    gains = dict(sorted_items)
    top_bottleneck, top_gain = sorted_items[0]
    return {
        "gains": gains,
        "top_bottleneck": top_bottleneck,
        "top_gain": float(top_gain),
    }


def scene_cluster_bootstrap_ci(
    ep_success: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 400,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Khoảng tin cậy Bootstrap theo cụm cảnh (Scene-Cluster Bootstrap)."""
    ep = np.asarray(ep_success, dtype=float).ravel()
    cids = np.asarray(cluster_ids).ravel()
    if ep.shape != cids.shape:
        raise ValueError("ep_success và cluster_ids phải cùng kích thước")
    if ep.size == 0 or n_boot <= 0:
        raise ValueError("Dữ liệu hoặc n_boot không hợp lệ")

    uniq = np.unique(cids)
    n_clusters = len(uniq)
    # Tổng hợp sẵn tổng thành công và kích thước từng cụm để tăng tốc vòng lặp bootstrap
    cluster_sums = {u: float(np.sum(ep[cids == u])) for u in uniq}
    cluster_counts = {u: int(np.sum(cids == u)) for u in uniq}

    rng = np.random.default_rng(seed)
    boot_rates = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen = rng.choice(uniq, size=n_clusters, replace=True)
        total_pass = sum(cluster_sums[u] for u in chosen)
        total_items = sum(cluster_counts[u] for u in chosen)
        boot_rates[b] = total_pass / float(total_items)

    low = float(np.percentile(boot_rates, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_rates, 100.0 * (1.0 - alpha / 2.0)))
    return (low, high)
