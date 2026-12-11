#!/usr/bin/env python3
"""Supplementary analyses on stored outputs; no backbone and no device run.

Run after evaluate_pooling_baselines.py. Parts, each can be left out with --skip:
  bootstrap  difference of medians with a 95 % temporal block-bootstrap interval
             for the six Table II pairs and for partitioned against exhaustive
             retrieval per strategy, real flights pooled. Blocks of 10, 20 and 40
             consecutive frames within each flight, the last shorter block kept;
             blocks resampled from all flights (pooled) or within each flight
             (stratified). Also frame-level Wilcoxon and exact McNemar tests with
             Holm correction, pooled and per flight.
  tiles      tiles scored per query (sum of the occupancy of the selected pages)
             and coarse recall for each catalogue and k_p in --tile-configs.
  nearest    distance from each query position to the nearest tile centre.
  edge       per condition mean and between-run SD of the stage timings and the
             energy of the device runs in --edge-runs-csv, and Fig. 5 with page
             load drawn inside the search stage. Run ids in that file read
             <dataset>_<strategy>_<config>_<kind>_r<rep>; the dataset label
             synthetic_v1 denotes the 200-query synthetic set.

Writes table_S3_block_bootstrap.csv, table_S3_blocks.csv,
real_pairs_per_flight.csv, table_S4_tiles_scored.csv,
tiles_scored_per_query.csv, nearest_centre_reference.json,
nearest_centre_per_query.csv, table_IV_corrected.csv,
fig5_latency_corrected.png/.pdf, sanity_checks.json and run_manifest.json."""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from uavloc.offline import (
    FLIGHTS,
    Checks,
    FeatureSet,
    Retriever,
    load_catalogs,
    load_query_sets,
    page_ids,
)  # noqa: E402
from uavloc.stats import Bootstrap, diff_medians, holm, mcnemar_exact, median_paired, wilcoxon_p  # noqa: E402

STRATEGIES = ["cls", "mean_patch", "radial_3072", "multirot"]
LABEL = {"cls": "CLS", "mean_patch": "mean-patch", "radial_3072": "radial", "multirot": "multi-rotation"}
TABLE_II_PAIRS = [
    ("cls", "mean_patch"),
    ("cls", "radial_3072"),
    ("cls", "multirot"),
    ("mean_patch", "radial_3072"),
    ("mean_patch", "multirot"),
    ("radial_3072", "multirot"),
]
EXPECTED_PAGES = {"p2048": 6, "p1000": 20, "p600": 63}
PAPER_MCNEMAR_HOLM = {
    ("cls", "mean_patch"): 1.9e-9,
    ("cls", "radial_3072"): 2.8e-14,
    ("cls", "multirot"): 1.8e-6,
    ("mean_patch", "radial_3072"): 0.0187,
    ("mean_patch", "multirot"): 0.636,
    ("radial_3072", "multirot"): 1.6e-3,
}
PAPER_TILES = {
    ("synthetic", "p2048", 3, "cls"): (42.26, 0.760),
    ("synthetic", "p600", 32, "cls"): (33.89, 0.960),
    ("synthetic", "p1000", 10, "cls"): (34.06, 0.930),
    ("synthetic", "p2048", 3, "radial_3072"): (51.22, None),
    ("synthetic", "p1000", 10, "radial_3072"): (39.16, None),
    ("synthetic", "p600", 32, "radial_3072"): (38.07, None),
}
PAPER_EDGE = {
    ("synthetic_v1", "cls", "p2048", "synthetic_eval07"): {"total": 49.06, "energy": 1.034, "inference": 30.43},
    ("synthetic_v1", "radial", "p2048", "synthetic_eval07"): {"total": 55.75, "energy": 1.103, "inference": 34.01},
    ("synthetic_v1", "multirot", "p2048", "synthetic_eval07"): {"total": 154.32, "energy": 2.701, "inference": 125.94},
    ("synthetic_v1", "cls", "flat", "flat_harness"): {"search": 0.404},
    ("synthetic_v1", "cls", "p2048", "paging_harness"): {"search": 0.792},
    ("synthetic_v1", "radial", "flat", "flat_harness"): {"search": 3.389},
    ("synthetic_v1", "radial", "p2048", "paging_harness"): {"search": 3.407},
}
RUN_RE = re.compile(r"^(synthetic_v1|flight_\d+m_\d+)_(cls|radial|multirot|mean_patch)_(flat|p\d+)_(.+)_r(\d+)$")
EDGE_COLUMNS = {
    "decode": "decode_ms_mean",
    "preprocess": "preprocess_ms_mean",
    "inference": "inference_ms_mean",
    "search": "search_ms_mean",
    "page_load": "page_load_ms_mean",
    "total": "total_ms_mean",
    "energy": "energy_j_per_query",
}


def load_per_query(results: Path, ds: str, backend: str) -> pd.DataFrame:
    p = results / f"per_query_{ds}_{backend}.csv"
    if not p.is_file():
        raise SystemExit(f"missing {p}; run evaluate_pooling_baselines.py first")
    return pd.read_csv(p)


def part_bootstrap(args, qsets: dict, out: Path, C: Checks) -> None:
    print("\n== block bootstrap ==")
    results = Path(args.pooling_dir)
    err = {b: {} for b in ("exhaustive", "partitioned")}
    flight_of, rank_in = [], []
    for fid in FLIGHTS:
        n = len(qsets[fid])
        for b in err:
            pq = load_per_query(results, fid, b)
            C.check(
                f"per-query order {fid}/{b} == ground-truth time order",
                pq["key"].astype(str).tolist() == qsets[fid]["key"].astype(str).tolist(),
                f"n={len(pq)}",
            )
            for v in STRATEGIES:
                err[b].setdefault(v, []).append(pq[f"err_{v}"].to_numpy(float))
        steps = np.diff(qsets[fid]["timestamp_video_s"].to_numpy(float))
        C.info(
            f"{fid} frame spacing [s]", f"median {np.median(steps):.3f}, min {steps.min():.3f}, max {steps.max():.3f}"
        )
        flight_of += [fid] * n
        rank_in += list(range(n))
    for b in err:
        for v in STRATEGIES:
            err[b][v] = np.concatenate(err[b][v])
    flight_of, rank_in = np.array(flight_of), np.array(rank_in)
    n_all = len(flight_of)
    C.check("real frames", n_all == 1104, f"{n_all}")

    brows = []
    for L in args.block_lengths:
        for fid in FLIGHTS:
            n = len(qsets[fid])
            sizes = np.bincount(np.arange(n) // L)
            brows.append(
                {
                    "block_frames": L,
                    "flight": fid,
                    "n_frames": n,
                    "n_blocks": len(sizes),
                    "full_blocks": int(np.sum(sizes == L)),
                    "last_block_frames": int(sizes[-1]),
                }
            )
    B = pd.DataFrame(brows)
    B.to_csv(out / "table_S3_blocks.csv", index=False)
    print(B.to_string(index=False))
    if 20 in args.block_lengths:
        nb20 = int(B[B.block_frames == 20].n_blocks.sum())
        C.check("56 blocks at 20 frames", nb20 == 56, f"{nb20}")

    comparisons = []
    for be in ("partitioned", "exhaustive"):
        for a, b in TABLE_II_PAIRS:
            comparisons.append((f"{LABEL[a]} vs {LABEL[b]}", be, a, be, b))
    for v in STRATEGIES:
        comparisons.append((f"{LABEL[v]}: partitioned vs exhaustive", "partitioned", v, "exhaustive", v))

    rows = []
    for L in args.block_lengths:
        blocks = np.array([f"{f}_{r // L:03d}" for f, r in zip(flight_of, rank_in)])
        for stratified in (False, True):
            bs = Bootstrap(n_all, args.n_boot, args.seed, blocks=blocks, strata=flight_of if stratified else None)
            for label, ba, a, bb, b in comparisons:
                x, y = err[ba][a], err[bb][b]
                obs = diff_medians(x, y)
                dist = bs.distribution(diff_medians, [x, y])
                lo, hi = (float(v) for v in np.percentile(dist, [2.5, 97.5]))
                row = {
                    "comparison": label,
                    "backend": ba if ba == bb else f"{ba} - {bb}",
                    "a": a,
                    "b": b,
                    "block_frames": L,
                    "resampling": "stratified by flight" if stratified else "pooled",
                    "n_blocks": len(np.unique(blocks)),
                    "median_a_m": float(np.median(x)),
                    "median_b_m": float(np.median(y)),
                    "diff_medians_m": obs,
                    "ci95_lo_m": lo,
                    "ci95_hi_m": hi,
                    "ci_excludes_0": bool(lo > 0 or hi < 0),
                    "share_boot_same_sign": float(np.mean(np.sign(dist) == np.sign(obs))),
                }
                if L == 20 and not stratified:
                    plo, phi = bs.ci(median_paired, [x, y])
                    row.update(
                        {"median_paired_diff_m": median_paired(x, y), "mpd_ci95_lo_m": plo, "mpd_ci95_hi_m": phi}
                    )
                rows.append(row)
        print(f"  block length {L} done")
    T = pd.DataFrame(rows)
    T.to_csv(out / "table_S3_block_bootstrap.csv", index=False)

    pt = results / "paired_tests.csv"
    if pt.is_file():
        ref = pd.read_csv(pt)
        ref = ref[(ref.family == "tableII") & (ref.dataset == "real_all")]
        for _, r in ref.iterrows():
            m = T[
                (T.a == r.a)
                & (T.b == r.b)
                & (T.backend == r.backend)
                & (T.block_frames == 20)
                & (T.resampling == "pooled")
            ]
            if len(m) == 1:
                ok = (
                    abs(m.ci95_lo_m.iloc[0] - r.diff_median_ci_lo) < 1e-6
                    and abs(m.ci95_hi_m.iloc[0] - r.diff_median_ci_hi) < 1e-6
                )
                C.check(
                    f"CI == paired_tests.csv {r.backend} {r.a}/{r.b}",
                    ok,
                    f"[{m.ci95_lo_m.iloc[0]:.1f}, {m.ci95_hi_m.iloc[0]:.1f}] "
                    f"vs [{r.diff_median_ci_lo:.1f}, {r.diff_median_ci_hi:.1f}]",
                )

    frows = []
    for scope in ["real_all", *FLIGHTS]:
        mask = np.ones(n_all, bool) if scope == "real_all" else flight_of == scope
        for be in ("partitioned", "exhaustive"):
            fam = []
            for a, b in TABLE_II_PAIRS:
                x, y = err[be][a][mask], err[be][b][mask]
                na, nb, pm = mcnemar_exact(x <= args.tolerance_m, y <= args.tolerance_m)
                fam.append(
                    {
                        "scope": scope,
                        "backend": be,
                        "a": a,
                        "b": b,
                        "n": int(mask.sum()),
                        "median_a_m": float(np.median(x)),
                        "median_b_m": float(np.median(y)),
                        "wilcoxon_p": wilcoxon_p(x, y),
                        "mcnemar_a_only": na,
                        "mcnemar_b_only": nb,
                        "mcnemar_p": pm,
                    }
                )
            for r, pw, pm in zip(fam, holm([r["wilcoxon_p"] for r in fam]), holm([r["mcnemar_p"] for r in fam])):
                r["wilcoxon_p_holm"], r["mcnemar_p_holm"] = pw, pm
            frows += fam
    F = pd.DataFrame(frows)
    F.to_csv(out / "real_pairs_per_flight.csv", index=False)
    for (a, b), e in PAPER_MCNEMAR_HOLM.items():
        r = F[(F.scope == "real_all") & (F.backend == "partitioned") & (F.a == a) & (F.b == b)].iloc[0]
        C.check(
            f"Table II McNemar Holm {a}/{b}", abs(r.mcnemar_p_holm - e) <= 0.06 * e, f"{r.mcnemar_p_holm:.3g} vs {e}"
        )

    view = T[(T.block_frames == 20) & (T.resampling == "pooled")]
    print(
        "\n"
        + view[["comparison", "backend", "diff_medians_m", "ci95_lo_m", "ci95_hi_m", "ci_excludes_0"]]
        .round(1)
        .to_string(index=False)
    )


def part_tiles(args, cats: dict, qsets: dict, out: Path, C: Checks) -> None:
    print("\n== tiles scored ==")
    feat = Path(args.features_dir)
    T = FeatureSet(feat, "tiles")
    tile_ids = T.keys["tile_id"].to_numpy(np.int64)
    pages = {}
    for c, cat in cats.items():
        C.check(
            f"{c} catalogue in tile-feature order",
            np.array_equal(cat["tile_id"].to_numpy(np.int64), tile_ids),
            f"{len(cat)}",
        )
        pages[c] = cat["page_id"].astype(str).to_numpy()
        same = np.mean(page_ids(cat, float(cat["page_size_m"].iloc[0])) == pages[c])
        C.check(f"{c} page_id recomputable", same == 1.0, f"{same:.4f}")
        if c in EXPECTED_PAGES:
            C.check(f"{c} pages", len(np.unique(pages[c])) == EXPECTED_PAGES[c], f"{len(np.unique(pages[c]))}")
        occ = pd.Series(pages[c]).value_counts()
        C.info(f"{c} occupancy min/median/max", f"{occ.min()} / {occ.median()} / {occ.max()}")
    tile_xy = next(iter(cats.values()))[["center_x", "center_y"]].to_numpy(float)

    tv = {"cls": T["cls"], "mean_patch": T["mean_patch"], "radial_3072": T["radial"]}
    tv["multirot"] = tv["radial_3072"]
    sets = {"synthetic": ["synthetic"], "real_all": list(FLIGHTS)}
    qv, gt = {}, {}
    for ds, members in sets.items():
        parts = {v: [] for v in STRATEGIES}
        g = []
        for m in members:
            S = FeatureSet(feat, m)
            C.check(f"features {m} in ground-truth order", S.same_order(qsets[m]["key"]), f"n={len(S.keys)}")
            parts["cls"].append(S["cls"])
            parts["mean_patch"].append(S["mean_patch"])
            parts["radial_3072"].append(S["radial"])
            parts["multirot"].append(S["radial_rot"])
            g.append(qsets[m][["gt_x", "gt_y"]].to_numpy(float))
        qv[ds] = {v: np.concatenate(parts[v]) for v in STRATEGIES}
        gt[ds] = np.concatenate(g)

    configs = [(c, int(k)) for c, k in (s.split(":") for s in args.tile_configs)]
    rows, pq_rows = [], []
    for c, kp in configs:
        for v in args.tile_variants:
            ret = Retriever(tv[v], pages[c], kp)
            occ = ret.member.sum(axis=1)
            for ds in sets:
                q = qv[ds][v]
                scores, sel = ret.scores(q, "partitioned")
                top = np.argmax(scores, axis=1)
                ex = ret.top1(q, "exhaustive")
                n_scored = sel.astype(np.int64) @ occ
                hit = sel[np.arange(len(ex)), ret.page_idx[ex]]
                e = np.linalg.norm(tile_xy[top] - gt[ds], axis=1)
                rho = kp / len(ret.pages)
                q1, q3 = np.percentile(n_scored, [25, 75])
                rows.append(
                    {
                        "dataset": ds,
                        "config": c,
                        "k_p": kp,
                        "n_pages": len(ret.pages),
                        "rho": rho,
                        "rho_N": rho * len(tile_ids),
                        "variant": v,
                        "n": len(q),
                        "tiles_median": float(np.median(n_scored)),
                        "tiles_q1": float(q1),
                        "tiles_q3": float(q3),
                        "tiles_min": int(n_scored.min()),
                        "tiles_max": int(n_scored.max()),
                        "tiles_mean": float(n_scored.mean()),
                        "tiles_sd": float(n_scored.std(ddof=1)),
                        "coarse_recall": float(hit.mean()),
                        "median_error_m": float(np.median(e)),
                    }
                )
                pq_rows.append(
                    pd.DataFrame(
                        {
                            "dataset": ds,
                            "config": c,
                            "k_p": kp,
                            "variant": v,
                            "query": np.arange(len(q)),
                            "tiles_scored": n_scored,
                            "coarse_hit": hit,
                            "error_m": e,
                        }
                    )
                )
                ref = PAPER_TILES.get((ds, c, kp, v))
                if ref:
                    C.check(
                        f"median {ds}/{c}/k{kp}/{v}",
                        abs(rows[-1]["median_error_m"] - ref[0]) <= max(0.6, 0.005 * ref[0]),
                        f"{rows[-1]['median_error_m']:.2f} vs {ref[0]}",
                    )
                    if ref[1] is not None:
                        C.check(
                            f"coarse recall {ds}/{c}/k{kp}/{v}",
                            abs(rows[-1]["coarse_recall"] - ref[1]) <= 0.0026,
                            f"{rows[-1]['coarse_recall']:.3f} vs {ref[1]}",
                        )
            print(f"  {c} k_p={kp} {v} done")
    T = pd.DataFrame(rows)
    T.to_csv(out / "table_S4_tiles_scored.csv", index=False)
    pd.concat(pq_rows).to_csv(out / "tiles_scored_per_query.csv", index=False)
    print(
        "\n"
        + T[T.dataset == "synthetic"][
            [
                "config",
                "k_p",
                "variant",
                "tiles_median",
                "tiles_q1",
                "tiles_q3",
                "tiles_min",
                "tiles_max",
                "coarse_recall",
                "median_error_m",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


def part_nearest(args, cats: dict, qsets: dict, out: Path, C: Checks) -> None:
    print("\n== nearest tile centre ==")
    cat = next(iter(cats.values()))
    xy = cat[["center_x", "center_y"]].to_numpy(float)
    stride = float(cat["stride_m"].iloc[0])
    res = {"theoretical_median_m": stride / np.sqrt(2 * np.pi), "tolerance_m": args.tolerance_m}
    rows = []
    groups = {"synthetic": ["synthetic"], "real_all": list(FLIGHTS), **{f: [f] for f in FLIGHTS}}
    for ds, members in groups.items():
        g = np.concatenate([qsets[m][["gt_x", "gt_y"]].to_numpy(float) for m in members])
        d = np.sqrt(((g[:, None, :] - xy[None, :, :]) ** 2).sum(-1)).min(axis=1)
        res[ds] = {
            "n": int(len(d)),
            "median_m": float(np.median(d)),
            "mean_m": float(d.mean()),
            "max_m": float(d.max()),
            "n_within_tol": int(np.sum(d <= args.tolerance_m)),
            "share_within_tol": float(np.mean(d <= args.tolerance_m)),
        }
        if ds in ("synthetic", "real_all"):
            rows.append(pd.DataFrame({"dataset": ds, "query": np.arange(len(d)), "nearest_centre_m": d}))
        print(
            f"  {ds}: median {res[ds]['median_m']:.2f} m, within {args.tolerance_m:g} m: "
            f"{res[ds]['n_within_tol']}/{res[ds]['n']} ({100 * res[ds]['share_within_tol']:.1f} %)"
        )
    bound = stride / np.sqrt(2)
    C.check(
        f"synthetic nearest-centre max <= s/sqrt(2) ({bound:.1f} m)",
        res["synthetic"]["max_m"] <= bound + 0.01,
        f"{res['synthetic']['max_m']:.2f} m",
    )
    (out / "nearest_centre_reference.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.concat(rows).to_csv(out / "nearest_centre_per_query.csv", index=False)


def part_edge(args, out: Path, C: Checks) -> None:
    print("\n== edge timing and energy ==")
    df = pd.read_csv(args.edge_runs_csv)
    m = df["run_id"].astype(str).str.extract(RUN_RE)
    df["dataset"], df["strategy"], df["config"], df["kind"], df["rep"] = m[0], m[1], m[2], m[3], m[4]
    C.check("run ids parsed", df["dataset"].notna().all(), f"{df['dataset'].notna().sum()}/{len(df)}")
    keys = ["dataset", "strategy", "config", "kind"]
    reps = df.groupby(keys).size()
    C.check(
        "15 conditions x 3 runs",
        len(df) == 45 and len(reps) == 15 and (reps == 3).all(),
        f"{len(df)} runs, {len(reps)} conditions, runs per condition {sorted(set(reps.tolist()))}",
    )
    rows = []
    for key, g in df.groupby(keys):
        backend = "flat" if key[2] == "flat" else f"partitioned {key[2]}"
        r = {
            "dataset": key[0],
            "strategy": key[1],
            "config": key[2],
            "kind": key[3],
            "n_runs": len(g),
            "measured": ("search stage only" if "harness" in key[3] else "full pipeline") + f", {backend}",
        }
        for k, c in EDGE_COLUMNS.items():
            if c not in g:
                continue
            v = g[c].to_numpy(float)
            n_ok = int(np.isfinite(v).sum())
            r[f"{k}_mean"] = float(np.nanmean(v)) if n_ok else np.nan
            r[f"{k}_sd"] = float(np.nanstd(v, ddof=1)) if n_ok > 1 else np.nan
        rows.append(r)
    T = pd.DataFrame(rows).sort_values(["kind", "dataset", "strategy", "config"])
    for key, exp in PAPER_EDGE.items():
        s = T[(T.dataset == key[0]) & (T.strategy == key[1]) & (T.config == key[2]) & (T.kind == key[3])]
        for k, e in exp.items():
            if len(s) and f"{k}_mean" in s:
                got = s[f"{k}_mean"].iloc[0]
                C.check(f"Table IV {'/'.join(key)} {k}", abs(got - e) <= 0.006 * max(e, 1), f"{got:.3f} vs {e}")
    full = T[T.measured.str.startswith("full")]
    stacked = full[["decode_mean", "preprocess_mean", "inference_mean", "search_mean"]].sum(axis=1)
    C.check(
        "total == decode + preprocess + inference + search (page load inside search)",
        np.allclose(stacked, full["total_mean"], atol=0.05),
        f"max |diff| {np.abs(stacked - full['total_mean']).max():.3f} ms",
    )
    real = T[(T.kind == "real_eval08") & (T.strategy == "cls")]
    if len(real) == 3:
        agg = {k: float(real[f"{k}_mean"].mean()) for k in ("total", "decode", "inference", "energy")}
        agg["decode_share"] = agg["decode"] / agg["total"]
        agg["fps"], agg["fps_without_decode"] = 1000 / agg["total"], 1000 / (agg["total"] - agg["decode"])
        agg["power_w"] = agg["energy"] / (agg["total"] / 1000)
        C.info("real CLS (partitioned), mean of three flights", {k: round(v, 4) for k, v in agg.items()})
        C.check("real CLS total ~ 136 ms", abs(agg["total"] - 136.04) < 0.5, f"{agg['total']:.2f}")
    T.to_csv(out / "table_IV_corrected.csv", index=False)
    print(
        T[["dataset", "strategy", "config", "kind", "measured", "total_mean", "total_sd", "energy_mean", "energy_sd"]]
        .round(3)
        .to_string(index=False)
    )
    if not args.no_figure:
        fig5(T, out)


def fig5(T: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 11})
    full = T[T.measured.str.startswith("full")]
    order = [
        ("flight_080m_01", "cls", "p2048"),
        ("flight_100m_01", "cls", "p2048"),
        ("flight_120m_01", "cls", "p2048"),
        ("flight_080m_01", "radial", "p2048"),
        ("flight_100m_01", "radial", "p2048"),
        ("flight_120m_01", "radial", "p2048"),
        ("synthetic_v1", "cls", "p2048"),
        ("synthetic_v1", "multirot", "p2048"),
        ("synthetic_v1", "radial", "p1000"),
        ("synthetic_v1", "radial", "p2048"),
        ("synthetic_v1", "radial", "p600"),
    ]
    rows, labels = [], []
    for d, s, c in order:
        r = full[(full.dataset == d) & (full.strategy == s) & (full.config == c)]
        if len(r):
            rows.append(r.iloc[0])
            labels.append(f"{int(d.split('_')[1][:3])} m AGL, {s}" if d.startswith("flight") else f"syn. {c}, {s}")
    segments = [
        ("decode", "decode_mean", "#c8ccd1"),
        ("preprocess", "preprocess_mean", "#86b8e8"),
        ("inference", "inference_mean", "#173f6b"),
        ("search", None, "#1c9c8c"),
        ("page load (within search)", "page_load_mean", "#e8892b"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for name, c, color in segments:
        if c is None:
            v = np.array([r["search_mean"] - r.get("page_load_mean", 0.0) for r in rows])
        else:
            v = np.array([r.get(c, np.nan) for r in rows], float)
        v = np.nan_to_num(v)
        ax.barh(y, v, left=left, color=color, label=name, height=0.72)
        left += v
    for yi, r in zip(y, rows):
        ax.text(r["total_mean"] + 1.5, yi, f"{r['total_mean']:.0f}", va="center")
    ax.set_yticks(y, labels)
    ax.set_xlabel("per-query latency [ms]")
    ax.set_xlim(0, max(r["total_mean"] for r in rows) * 1.12)
    ax.legend(
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.42, -0.16),
        frameon=False,
        fontsize=9.5,
        handlelength=1.2,
        columnspacing=0.9,
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig5_latency_corrected.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", required=True)
    p.add_argument("--pooling-dir", required=True, help="output directory of evaluate_pooling_baselines.py")
    p.add_argument("--catalog-csv", nargs="+", required=True)
    p.add_argument("--queries-dir", required=True)
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--edge-runs-csv", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--block-lengths", type=int, nargs="+", default=[10, 20, 40])
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tolerance-m", type=float, default=30.0)
    p.add_argument("--tile-configs", nargs="+", default=["p2048:3", "p1000:10", "p600:32", "p1000:3", "p600:3"])
    p.add_argument("--tile-variants", nargs="+", default=STRATEGIES)
    p.add_argument("--skip", nargs="*", default=[], choices=["bootstrap", "tiles", "nearest", "edge"])
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()
    if "edge" not in args.skip and args.edge_runs_csv is None:
        p.error("--edge-runs-csv is required unless --skip edge")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    C = Checks()
    cats = load_catalogs(args.catalog_csv)
    qsets = load_query_sets(Path(args.queries_dir), Path(args.gt_dir))
    if "nearest" not in args.skip:
        part_nearest(args, cats, qsets, out, C)
    if "edge" not in args.skip:
        part_edge(args, out, C)
    if "tiles" not in args.skip:
        part_tiles(args, cats, qsets, out, C)
    if "bootstrap" not in args.skip:
        part_bootstrap(args, qsets, out, C)

    C.write(out / "sanity_checks.json")
    (out / "run_manifest.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "args": vars(args),
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nOutputs in {out}")
    if C.failed:
        print(f"{len(C.failed)} check(s) failed: {C.failed}")
        sys.exit(2)


if __name__ == "__main__":
    main()
