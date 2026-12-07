"""Standalone paired statistical significance suite for SieveVL-0.8B (Information Fusion).

Reproduces all 21 primary paired significance comparisons reported in Supplementary Table S6
directly from the bundled per-item prediction logs in stats/per_item/*.jsonl using only
NumPy and the Python standard library (B=10,000 resamples, seed=20261204):
  - Exact two-sided binomial McNemar test
  - Paired / page-clustered bootstrap 95% confidence intervals (B=10,000)
  - Paired / page-clustered sign-flip permutation tests (B=10,000)
  - Paired AUROC bootstrap test (B=10,000)
  - Family-wise Holm-Bonferroni (p_Holm) and Benjamini-Hochberg FDR (q_BH) corrections

Usage:
    python stats/run_paired_stats.py
    python stats/run_paired_stats.py --verify stats/inffus_significance_report.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

STATS_DIR = Path(__file__).resolve().parent
PER_ITEM_DIR = STATS_DIR / "per_item"
SEED = 20261204
N_BOOT = 10_000


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _exact_binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(lo + 1))
    return min(1.0, float(2.0 * tail / (2**n)))


def _wilcoxon_two_sided(nz: np.ndarray) -> float:
    n = len(nz)
    if n == 0:
        return 1.0
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_d[order[j]] == abs_d[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        t = j - i
        if t > 1:
            tie_corr += t * (t * t - 1)
        i = j
    w_pos = float(ranks[nz > 0].sum())
    mu = n * (n + 1) / 4.0
    var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var <= 0.0:
        return 1.0
    z = (abs(w_pos - mu) - 0.5) / math.sqrt(var)
    return float(math.erfc(max(0.0, z) / math.sqrt(2.0)))


def _fast_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def exact_mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    a_bin = (a >= 0.5).astype(int)
    b_bin = (b >= 0.5).astype(int)
    wins = int(np.sum((a_bin == 1) & (b_bin == 0)))
    losses = int(np.sum((a_bin == 0) & (b_bin == 1)))
    ties = int(len(a_bin) - wins - losses)
    return {"wins": wins, "losses": losses, "ties": ties, "p_mcnemar": _exact_binom_two_sided(min(wins, losses), wins + losses)}


def paired_continuous_stats(a: np.ndarray, b: np.ndarray, seed: int = SEED, scale: float = 100.0) -> dict:
    diff = a - b
    n = len(diff)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(N_BOOT, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_perm = float((1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) / (N_BOOT + 1))
    nz = diff[np.abs(diff) > 1e-12]
    p_wilcox = _wilcoxon_two_sided(nz) if len(nz) >= 5 else (1.0 if len(nz) == 0 else p_perm)
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": int(n),
        "mean_a": round(float(a.mean()) * scale, 2),
        "mean_b": round(float(b.mean()) * scale, 2),
        "delta": round(obs * scale, 2),
        "ci95": [round(float(lo) * scale, 2), round(float(hi) * scale, 2)],
        "p_perm": p_perm,
        "p_wilcoxon": p_wilcox,
        "cohens_dz": round((obs / sd) if sd > 1e-12 else 0.0, 3),
    }


def paired_cluster_stats(clusters: list[str], a: np.ndarray, b: np.ndarray, seed: int = SEED, scale: float = 100.0) -> dict:
    diff = a - b
    uniq = sorted(set(clusters))
    c_sums = np.array([diff[[i for i, c in enumerate(clusters) if c == u]].sum() for u in uniq], dtype=np.float64)
    c_cnts = np.array([sum(1 for c in clusters if c == u) for u in uniq], dtype=np.float64)
    g = len(uniq)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(N_BOOT, g))
    boot_means = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(N_BOOT, g))
    perm_means = (signs * c_sums[None, :]).sum(axis=1) / c_cnts.sum()
    p_perm = float((1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) / (N_BOOT + 1))
    return {
        "n_items": int(len(diff)),
        "n_clusters": int(g),
        "mean_a": round(float(a.mean()) * scale, 2),
        "mean_b": round(float(b.mean()) * scale, 2),
        "delta": round(obs * scale, 2),
        "ci95": [round(float(lo) * scale, 2), round(float(hi) * scale, 2)],
        "p_cluster_perm": p_perm,
    }


def paired_binary_stats(a: np.ndarray, b: np.ndarray, seed: int = SEED) -> dict:
    res = paired_continuous_stats(a, b, seed=seed, scale=100.0)
    res.update(exact_mcnemar(a, b))
    return res


def paired_auroc_bootstrap(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, seed: int = SEED) -> dict:
    auc_a = _fast_auroc(y, s_a)
    auc_b = _fast_auroc(y, s_b)
    obs = auc_a - auc_b
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(N_BOOT, dtype=np.float64)
    for bi in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        diffs[bi] = 0.0 if yb.min() == yb.max() else (_fast_auroc(yb, s_a[idx]) - _fast_auroc(yb, s_b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_boot = float(2.0 * min((1 + np.sum(diffs <= 0.0)) / (N_BOOT + 1), (1 + np.sum(diffs >= 0.0)) / (N_BOOT + 1)))
    return {
        "n": int(n),
        "auroc_a": round(auc_a, 4),
        "auroc_b": round(auc_b, 4),
        "delta_pp": round(obs * 100.0, 2),
        "ci95_pp": [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)],
        "p_boot": min(1.0, p_boot),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running = min(running, (m / (rank + 1)) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj


def run_all(per_item_dir: Path) -> list[dict]:
    mp = read_jsonl(per_item_dir / "mpdocvqa_val238.jsonl")
    vr = read_jsonl(per_item_dir / "visual_rag_374.jsonl")
    mr = read_jsonl(per_item_dir / "mrag_bench_1353.jsonl")
    fu = read_jsonl(per_item_dir / "funsd_84.jsonl")
    xf = read_jsonl(per_item_dir / "xfund_94.jsonl")
    iv = read_jsonl(per_item_dir / "internal_583.jsonl")

    mr_gold = [r for r in mr if r["has_gold"] == 1]
    mr_y = np.array([r["has_gold"] for r in mr], dtype=np.int64)
    fu_clusters = [r["page_id"] for r in fu]
    xf_clusters = [r["page_id"] for r in xf]

    def arr(rows, k1, k2):
        return np.array([float(r[k1][k2]) for r in rows], dtype=np.float64)

    def vr_arr(m, k):
        return np.array([float(r["metrics"][m][k]) for r in vr], dtype=np.float64)

    specs = [
        ("MP-DocVQA Val-238 (27B ANLS)", "SieveVL-0.8B Top-2 vs All-Pages",
         paired_continuous_stats(arr(mp, "anls", "sievevl_top2"), arr(mp, "anls", "all_pages")), "p_perm"),
        ("MP-DocVQA Val-238 (27B ANLS)", "SieveVL-0.8B Top-2 vs 2B Top-2",
         paired_continuous_stats(arr(mp, "anls", "sievevl_top2"), arr(mp, "anls", "top2_2b")), "p_perm"),
        ("MP-DocVQA Val-238 (27B ANLS)", "SieveVL-0.8B Top-2 vs 8B Top-1",
         paired_continuous_stats(arr(mp, "anls", "sievevl_top2"), arr(mp, "anls", "top1_8b")), "p_perm"),
        ("MP-DocVQA Val-238 (27B ANLS)", "SieveVL-0.8B Casc. vs All-Pages",
         paired_continuous_stats(arr(mp, "anls", "sievevl_cascade"), arr(mp, "anls", "all_pages")), "p_perm"),
        ("MP-DocVQA Val-238 (Page Hit@1)", "SieveVL-0.8B (1536) vs 2B P(true)",
         paired_binary_stats(arr(mp, "page_hit1", "sievevl_1536"), arr(mp, "page_hit1", "2b_ptrue")), "p_mcnemar"),
        ("Visual-RAG 374 (Hit@1)", "SieveVL-0.8B vs CLIP",
         paired_binary_stats(vr_arr("sievevl", "h1"), vr_arr("clip", "h1")), "p_mcnemar"),
        ("Visual-RAG 374 (NDCG@5)", "SieveVL-0.8B vs CLIP",
         paired_continuous_stats(vr_arr("sievevl", "n5"), vr_arr("clip", "n5")), "p_perm"),
        ("Visual-RAG 374 (Hit@10)", "SieveVL-0.8B vs CLIP",
         paired_binary_stats(vr_arr("sievevl", "h10"), vr_arr("clip", "h10")), "p_mcnemar"),
        ("Visual-RAG 374 (Hit@5)", "SieveVL-0.8B vs 2B",
         paired_binary_stats(vr_arr("sievevl", "h5"), vr_arr("utility_2b", "h5")), "p_mcnemar"),
        ("MRAG-Bench 1353 (27B Acc)", "SieveVL-0.8B Filter (t=0) vs Query-only",
         paired_binary_stats(arr(mr, "acc_27b", "sievevl_filter_tau0"), arr(mr, "acc_27b", "query_only")), "p_mcnemar"),
        ("MRAG-Bench 1353 (27B Acc)", "SieveVL-0.8B Filter (t=0) vs CLIP",
         paired_binary_stats(arr(mr, "acc_27b", "sievevl_filter_tau0"), arr(mr, "acc_27b", "clip")), "p_mcnemar"),
        ("MRAG-Bench 1353 (27B Acc)", "SieveVL-0.8B Top-3 vs 2B P(true)",
         paired_binary_stats(arr(mr, "acc_27b", "sievevl_top3"), arr(mr, "acc_27b", "utility_2b_pt")), "p_mcnemar"),
        ("MRAG-Bench 1353 (Gold@1, N=756)", "SieveVL-0.8B vs CLIP",
         paired_binary_stats(arr(mr_gold, "gold_top1", "sievevl"), arr(mr_gold, "gold_top1", "clip")), "p_mcnemar"),
        ("MRAG-Bench 1353 (Gold@1, N=756)", "PureQA (0 syn) vs Syn7.2k (7.2k syn)",
         paired_binary_stats(arr(mr_gold, "gold_top1", "pureqa"), arr(mr_gold, "gold_top1", "syn72k")), "p_mcnemar"),
        ("MRAG-Bench 1353 (Empty AUROC)", "SieveVL-0.8B vs Syn3.1k",
         paired_auroc_bootstrap(mr_y, arr(mr, "max_logit", "sievevl"), arr(mr, "max_logit", "syn31k")), "p_boot"),
        ("MRAG-Bench 1353 (Empty AUROC)", "SieveVL-0.8B vs Frozen-Null",
         paired_auroc_bootstrap(mr_y, arr(mr, "max_logit", "sievevl"), arr(mr, "max_logit", "frozen_null")), "p_boot"),
        ("FUNSD-84 (27B ANLS, 42p clust)", "SieveVL-0.8B Casc. vs Frozen Tight",
         paired_cluster_stats(fu_clusters, arr(fu, "anls", "sievevl_cascade"), arr(fu, "anls", "frozen_vit_tight")), "p_cluster_perm"),
        ("FUNSD-84 (27B ANLS, 42p clust)", "SieveVL-0.8B Casc. vs Frozen Band",
         paired_cluster_stats(fu_clusters, arr(fu, "anls", "sievevl_cascade"), arr(fu, "anls", "frozen_vit_band")), "p_cluster_perm"),
        ("FUNSD-84 (27B ANLS, 42p clust)", "SieveVL-0.8B Casc. vs Full-Page",
         paired_cluster_stats(fu_clusters, arr(fu, "anls", "sievevl_cascade"), arr(fu, "anls", "full_page")), "p_cluster_perm"),
        ("XFUND-94 (Joint Exact, 47p clust)", "SieveVL-0.8B vs Frozen-ViT",
         paired_cluster_stats(xf_clusters, arr(xf, "joint_exact", "sievevl"), arr(xf, "joint_exact", "frozen_vit")), "p_cluster_perm"),
        ("Internal Val 583 (Pair Acc)", "SieveVL-0.8B vs Zero-shot 0.8B",
         paired_binary_stats(arr(iv, "pair_correct", "sievevl"), arr(iv, "pair_correct", "zero_shot_08b")), "p_mcnemar"),
    ]

    raw_ps = [float(entry[pkey]) for _, _, entry, pkey in specs]
    holm_ps = holm_bonferroni(raw_ps)
    bh_qs = benjamini_hochberg(raw_ps)

    rows = []
    for (bench, comp, entry, pkey), rp, hp, bq in zip(specs, raw_ps, holm_ps, bh_qs):
        rows.append({
            "benchmark": bench,
            "comparison": comp,
            "test_type": pkey,
            "delta_pp": entry.get("delta", entry.get("delta_pp")),
            "ci95_pp": entry.get("ci95", entry.get("ci95_pp")),
            "p_raw": rp,
            "p_holm": hp,
            "q_bh": bq,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-item-dir", type=Path, default=PER_ITEM_DIR)
    parser.add_argument("--verify", type=Path, default=None, help="Verify bit-for-bit parity against published report JSON")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    rows = run_all(args.per_item_dir)
    for idx, r in enumerate(rows, 1):
        print(
            f"{idx:2d}. {r['benchmark']:33s} | {r['comparison']:39s} | "
            f"d={r['delta_pp']:+6.2f}pp {r['ci95_pp']} | p={r['p_raw']:.4g} | "
            f"p_Holm={r['p_holm']:.4g} | q_BH={r['q_bh']:.4g}"
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"primary_family_adjusted": rows}, indent=2), encoding="utf-8")

    if args.verify:
        ref = json.loads(args.verify.read_text(encoding="utf-8"))["primary_family_adjusted"]
        assert len(rows) == len(ref) == 21
        for i, (got, exp) in enumerate(zip(rows, ref), 1):
            assert got["delta_pp"] == exp["delta_pp"], f"Row {i} delta mismatch: {got} vs {exp}"
            assert got["ci95_pp"] == exp["ci95_pp"], f"Row {i} CI mismatch: {got} vs {exp}"
            assert abs(got["p_raw"] - exp["p_raw"]) < 1e-12, f"Row {i} p_raw mismatch: {got} vs {exp}"
            assert abs(got["p_holm"] - exp["p_holm"]) < 1e-12, f"Row {i} p_holm mismatch: {got} vs {exp}"
            assert abs(got["q_bh"] - exp["q_bh"]) < 1e-12, f"Row {i} q_bh mismatch: {got} vs {exp}"
        print(f"\n[VERIFIED] All 21 primary rows match {args.verify.name} bit-for-bit!")


if __name__ == "__main__":
    main()
