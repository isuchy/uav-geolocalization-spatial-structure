#!/usr/bin/env python3
"""Evaluate training-free pooling baselines and the four strategies of the
paper on stored features, under exhaustive and partitioned retrieval.

Reads the features written by extract_features.py; no backbone is run.
Variants: cls, mean_patch, radial_3072, multirot (radial over four query
rotations, maximum per tile), gem_p3 and gem_p3_signed (GeM with p = 3),
vlad_k8 and vlad_k32 (VLAD with a spherical k-means vocabulary fitted on map
tile tokens only) and vlad_k32_pca384 (PCA fitted on map tiles only).
Partitioned retrieval uses the pages of --catalog-csv and --top-pages.

Writes summary.csv, paired_tests.csv (Wilcoxon with Holm correction, exact
McNemar at --tolerance-m, bootstrap interval of the difference of medians),
table_iii_completion.csv, table_pooling_baselines.csv,
per_query_<dataset>_<backend>.csv, sanity_checks.json and run_manifest.json.
Real-flight intervals use a temporal block bootstrap with blocks of
--block-frames consecutive frames within each flight."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from uavloc.offline import FLIGHTS, N_TILES, Checks, FeatureSet, Retriever, l2n, load_query_sets, pca_fit  # noqa: E402
from uavloc.stats import Bootstrap, holm, mcnemar_exact, wilcoxon_p  # noqa: E402

GRID = 32
DIM = 384
BINS = 8

PAPER_MEDIAN = {
    ("synthetic", "exhaustive", "cls"): 32.60,
    ("synthetic", "exhaustive", "mean_patch"): 32.75,
    ("synthetic", "exhaustive", "radial_3072"): 35.65,
    ("synthetic", "exhaustive", "multirot"): 36.28,
    ("synthetic", "partitioned", "cls"): 42.26,
    ("synthetic", "partitioned", "mean_patch"): 41.78,
    ("synthetic", "partitioned", "radial_3072"): 51.22,
    ("synthetic", "partitioned", "multirot"): 52.52,
    ("flight_080m_01", "exhaustive", "cls"): 250.0,
    ("flight_100m_01", "exhaustive", "cls"): 127.5,
    ("flight_120m_01", "exhaustive", "cls"): 68.7,
    ("flight_080m_01", "exhaustive", "radial_3072"): 614.2,
    ("flight_100m_01", "exhaustive", "radial_3072"): 939.4,
    ("flight_120m_01", "exhaustive", "radial_3072"): 1075.5,
    ("flight_080m_01", "exhaustive", "mean_patch"): 339.25,
    ("flight_100m_01", "exhaustive", "mean_patch"): 619.07,
    ("flight_120m_01", "exhaustive", "mean_patch"): 465.35,
    ("flight_080m_01", "partitioned", "cls"): 461.1,
    ("flight_100m_01", "partitioned", "cls"): 615.7,
    ("flight_120m_01", "partitioned", "cls"): 575.9,
    ("flight_080m_01", "partitioned", "radial_3072"): 1680.1,
    ("flight_100m_01", "partitioned", "radial_3072"): 1664.0,
    ("flight_120m_01", "partitioned", "radial_3072"): 1948.4,
    ("real_all", "exhaustive", "cls"): 124.84,
    ("real_all", "exhaustive", "mean_patch"): 426.09,
    ("real_all", "exhaustive", "radial_3072"): 932.94,
    ("real_all", "partitioned", "cls"): 566.2,
    ("real_all", "partitioned", "mean_patch"): 1271.2,
    ("real_all", "partitioned", "radial_3072"): 1756.8,
    ("real_all", "partitioned", "multirot"): 1691.4,
}
PAPER_RATE = {
    ("real_all", "partitioned", "cls", "le30"): 0.092,
    ("real_all", "partitioned", "mean_patch", "le30"): 0.053,
    ("real_all", "partitioned", "radial_3072", "le30"): 0.040,
    ("real_all", "partitioned", "multirot", "le30"): 0.056,
    ("synthetic", "partitioned", "cls", "gt500"): 0.180,
    ("synthetic", "partitioned", "mean_patch", "gt500"): 0.220,
    ("synthetic", "partitioned", "radial_3072", "gt500"): 0.265,
    ("synthetic", "partitioned", "multirot", "gt500"): 0.265,
}
PAPER_DISCORDANT = {
    ("cls", "mean_patch"): (49, 5),
    ("cls", "radial_3072"): (61, 3),
    ("cls", "multirot"): (52, 12),
    ("mean_patch", "radial_3072"): (20, 6),
    ("mean_patch", "multirot"): (18, 22),
    ("radial_3072", "multirot"): (4, 22),
}
PAPER_SYNTHETIC_P = {
    ("cls", "mean_patch"): 0.271,
    ("cls", "radial_3072"): 7.6e-4,
    ("cls", "multirot"): 0.0158,
    ("mean_patch", "radial_3072"): 1.2e-3,
    ("mean_patch", "multirot"): 0.0385,
    ("radial_3072", "multirot"): 0.271,
}
TABLE_II_PAIRS = list(PAPER_DISCORDANT)
VARIANTS = [
    "cls",
    "mean_patch",
    "radial_3072",
    "multirot",
    "gem_p3",
    "gem_p3_signed",
    "vlad_k8",
    "vlad_k32",
    "vlad_k32_pca384",
]
BASELINES = ["gem_p3", "gem_p3_signed", "vlad_k8", "vlad_k32", "vlad_k32_pca384"]
DIMS = {
    "cls": DIM,
    "mean_patch": DIM,
    "radial_3072": BINS * DIM,
    "multirot": BINS * DIM,
    "gem_p3": DIM,
    "gem_p3_signed": DIM,
    "vlad_k8": 8 * DIM,
    "vlad_k32": 32 * DIM,
    "vlad_k32_pca384": DIM,
}


def iter_chunks(tokens: np.ndarray, chunk: int):
    for s in range(0, len(tokens), chunk):
        yield s, np.asarray(tokens[s : s + chunk], dtype=np.float32)


def gem(tokens: np.ndarray, p: float, signed: bool, chunk: int = 32) -> np.ndarray:
    out = np.empty((len(tokens), DIM), np.float64)
    for s, x in iter_chunks(tokens, chunk):
        x = x.astype(np.float64)
        if signed:
            m = np.mean(np.sign(x) * np.abs(x) ** p, axis=1)
            out[s : s + len(x)] = np.sign(m) * np.abs(m) ** (1.0 / p)
        else:
            out[s : s + len(x)] = np.mean(np.clip(x, 1e-6, None) ** p, axis=1) ** (1.0 / p)
    return l2n(out)


def spherical_kmeans(x: np.ndarray, k: int, seed: int, iters: int = 100, tol: float = 1e-7) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    n = len(x)
    c = [x[rng.integers(n)]]
    d2 = 2.0 - 2.0 * (x @ c[0])
    for _ in range(1, k):
        prob = np.maximum(d2, 0) / np.maximum(d2.sum(), 1e-12)
        c.append(x[rng.choice(n, p=prob)])
        d2 = np.minimum(d2, 2.0 - 2.0 * (x @ c[-1]))
    c = l2n(np.vstack(c))
    prev = -np.inf
    for it in range(iters):
        sim = x @ c.T
        a = np.argmax(sim, axis=1)
        obj = float(sim[np.arange(n), a].mean())
        for j in range(k):
            m = a == j
            c[j] = x[m].sum(axis=0) if m.any() else x[rng.integers(n)]
        c = l2n(c)
        if obj - prev < tol:
            return c, it + 1
        prev = obj
    return c, iters


def vlad(tokens: np.ndarray, centroids: np.ndarray, chunk: int = 32) -> np.ndarray:
    k = len(centroids)
    out = np.empty((len(tokens), k * DIM), np.float64)
    for s, x in iter_chunks(tokens, chunk):
        x = l2n(x)
        a = np.argmax(x @ centroids.T, axis=2)
        for i in range(len(x)):
            v = np.zeros((k, DIM))
            np.add.at(v, a[i], x[i])
            v -= np.bincount(a[i], minlength=k)[:, None] * centroids
            out[s + i] = l2n(v).ravel()
    return l2n(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", required=True)
    p.add_argument("--catalog-csv", required=True)
    p.add_argument("--queries-dir", required=True)
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--top-pages", type=int, default=3)
    p.add_argument("--gem-p", type=float, default=3.0)
    p.add_argument("--vlad-sample-per-tile", type=int, default=64)
    p.add_argument("--tolerance-m", type=float, default=30.0)
    p.add_argument("--fail-m", type=float, default=500.0)
    p.add_argument("--block-frames", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-real", action="store_true")
    p.add_argument("--ignore-paper-check", action="store_true")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    feat = Path(args.features_dir)
    C = Checks()

    cat = pd.read_csv(args.catalog_csv)
    T = FeatureSet(feat, "tiles")
    tile_ids = T.keys["tile_id"].to_numpy(np.int64)
    C.check(
        "tile order == catalogue order",
        np.array_equal(tile_ids, cat["tile_id"].to_numpy(np.int64)),
        f"{len(tile_ids)} tiles",
    )
    cat_i = cat.set_index("tile_id")
    tile_xy = cat_i.loc[tile_ids, ["center_x", "center_y"]].to_numpy(float)
    page_of_tile = cat_i.loc[tile_ids, "page_id"].astype(str).to_numpy()
    config = f"p{int(round(float(cat['page_size_m'].iloc[0])))}"
    C.info("pages", f"{config}: {len(np.unique(page_of_tile))} pages, top_pages = {args.top_pages}")

    mp16 = np.vstack([l2n(l2n(x).mean(axis=1)) for _, x in iter_chunks(T.tokens, 64)])
    cos = np.sum(mp16 * l2n(T["mean_patch"]), axis=1)
    C.check("float16 tokens reproduce float32 mean-patch (tiles)", cos.min() > 0.9999, f"cos min {cos.min():.7f}")

    rng = np.random.default_rng(args.seed)
    take = [
        np.asarray(T.tokens[i])[rng.choice(GRID * GRID, args.vlad_sample_per_tile, replace=False)]
        for i in range(N_TILES)
    ]
    sample = l2n(np.vstack(take).astype(np.float32)).astype(np.float32)
    vocab, iters = {}, {}
    for k in (8, 32):
        vocab[k], iters[k] = spherical_kmeans(sample, k, args.seed)
    C.info("vlad vocabularies", {f"K={k}": f"{iters[k]} iterations on {len(sample)} tile tokens" for k in vocab})

    def build_all(S: FeatureSet) -> dict[str, np.ndarray]:
        v = {
            "cls": l2n(S["cls"]),
            "mean_patch": l2n(S["mean_patch"]),
            "radial_3072": l2n(S["radial"]),
            "gem_p3": gem(S.tokens, args.gem_p, signed=False),
            "gem_p3_signed": gem(S.tokens, args.gem_p, signed=True),
            "vlad_k8": vlad(S.tokens, vocab[8]),
            "vlad_k32": vlad(S.tokens, vocab[32]),
        }
        if "radial_rot" in S:
            v["multirot"] = l2n(S["radial_rot"])
        return v

    print("building tile descriptors ...")
    tv = build_all(T)
    mu, V, evr = pca_fit(tv["vlad_k32"], DIM)
    tv["vlad_k32_pca384"] = l2n((tv["vlad_k32"] - mu) @ V)
    tv["multirot"] = tv["radial_3072"]
    C.info("vlad_k32 PCA-384 explained variance (tiles)", round(evr, 4))
    ret = {v: Retriever(tv[v], page_of_tile, args.top_pages) for v in VARIANTS}

    names = ["synthetic"] + ([] if args.skip_real else list(FLIGHTS))
    qsets = load_query_sets(Path(args.queries_dir), Path(args.gt_dir), names=names)
    datasets: dict[str, dict] = {}
    for name in names:
        S = FeatureSet(feat, name)
        ref = qsets[name]
        C.check(f"{name} features in ground-truth order", S.same_order(ref["key"]), f"n={len(ref)}")
        qv = build_all(S)
        qv["vlad_k32_pca384"] = l2n((qv["vlad_k32"] - mu) @ V)
        cos0 = np.sum(l2n(S["radial_rot"][:, 0]) * l2n(S["radial"]), axis=1)
        C.check(f"{name} rotation 0 == radial", cos0.min() > 0.99999, f"cos min {cos0.min():.7f}")
        blocks = (
            None if name == "synthetic" else np.array([f"{name}_{r // args.block_frames:03d}" for r in range(len(ref))])
        )
        datasets[name] = {"q": qv, "gt": ref[["key", "gt_x", "gt_y"]].copy(), "blocks": blocks}

    if not args.skip_real:
        datasets["real_all"] = {
            "q": {v: np.concatenate([datasets[f]["q"][v] for f in FLIGHTS]) for v in VARIANTS},
            "gt": pd.concat([datasets[f]["gt"] for f in FLIGHTS], ignore_index=True),
            "blocks": np.concatenate([datasets[f]["blocks"] for f in FLIGHTS]),
        }
        nb = len(np.unique(datasets["real_all"]["blocks"]))
        C.info("real-flight blocks", f"{nb} blocks of up to {args.block_frames} frames")

    srows, trows = [], []
    tol = args.tolerance_m
    for ds, d in datasets.items():
        gxy = d["gt"][["gt_x", "gt_y"]].to_numpy(float)
        boot = Bootstrap(len(gxy), args.n_boot, args.seed, blocks=d["blocks"])
        for backend in ("exhaustive", "partitioned"):
            err, top = {}, {}
            for v in VARIANTS:
                ti = ret[v].top1(d["q"][v], backend)
                top[v], err[v] = tile_ids[ti], np.linalg.norm(tile_xy[ti] - gxy, axis=1)
                lo, hi = boot.ci(np.median, [err[v]])
                row = {
                    "dataset": ds,
                    "backend": backend,
                    "index_config": "flat" if backend == "exhaustive" else config,
                    "top_pages": np.nan if backend == "exhaustive" else args.top_pages,
                    "variant": v,
                    "dim": DIMS[v],
                    "n": len(gxy),
                    "median_m": float(np.median(err[v])),
                    "median_ci_lo": lo,
                    "median_ci_hi": hi,
                    "p90_m": float(np.percentile(err[v], 90)),
                    "mean_m": float(err[v].mean()),
                    "success_le_30m": float(np.mean(err[v] <= tol)),
                    "fail_gt_500m": float(np.mean(err[v] > args.fail_m)),
                    "coarse_recall": ret[v].coarse_recall(d["q"][v]) if backend == "partitioned" else np.nan,
                }
                srows.append(row)
                ref_m = PAPER_MEDIAN.get((ds, backend, v))
                if ref_m is not None:
                    C.check(
                        f"paper median {ds}/{backend}/{v}",
                        abs(row["median_m"] - ref_m) <= max(0.6, 0.005 * ref_m),
                        f"{row['median_m']:.2f} m vs {ref_m} m",
                    )
                for kind, col in (("le30", "success_le_30m"), ("gt500", "fail_gt_500m")):
                    ref_r = PAPER_RATE.get((ds, backend, v, kind))
                    if ref_r is not None:
                        C.check(
                            f"paper rate {ds}/{backend}/{v}/{kind}",
                            abs(row[col] - ref_r) <= 0.0015,
                            f"{row[col]:.4f} vs {ref_r}",
                        )
            pq = d["gt"].copy()
            for v in VARIANTS:
                pq[f"err_{v}"], pq[f"tile_{v}"] = err[v], top[v]
            pq.to_csv(out / f"per_query_{ds}_{backend}.csv", index=False)

            families = (
                ("tableII", TABLE_II_PAIRS),
                ("pooling", [(a, b) for a in BASELINES for b in ("cls", "mean_patch")]),
            )
            for family, pairs in families:
                fam = []
                for a, b in pairs:
                    na, nb_, p_mc = mcnemar_exact(err[a] <= tol, err[b] <= tol)
                    lo, hi = boot.ci(lambda x, y: np.median(x) - np.median(y), [err[a], err[b]])
                    fam.append(
                        {
                            "family": family,
                            "dataset": ds,
                            "backend": backend,
                            "a": a,
                            "b": b,
                            "median_a": float(np.median(err[a])),
                            "median_b": float(np.median(err[b])),
                            "diff_median_ci_lo": lo,
                            "diff_median_ci_hi": hi,
                            "mean_diff_m": float(np.mean(err[a] - err[b])),
                            "wilcoxon_p": wilcoxon_p(err[a], err[b]),
                            "mcnemar_a_only": na,
                            "mcnemar_b_only": nb_,
                            "mcnemar_p": p_mc,
                            "top1_agreement": float(np.mean(top[a] == top[b])),
                        }
                    )
                for r, p_adj in zip(fam, holm([r["wilcoxon_p"] for r in fam])):
                    r["wilcoxon_p_holm"] = p_adj
                    if family == "tableII" and backend == "partitioned":
                        key = (r["a"], r["b"])
                        if ds == "real_all":
                            exp = PAPER_DISCORDANT[key]
                            C.check(
                                f"Table II discordant {key}",
                                (r["mcnemar_a_only"], r["mcnemar_b_only"]) == exp,
                                f"{r['mcnemar_a_only']}/{r['mcnemar_b_only']} vs {exp[0]}/{exp[1]}",
                            )
                        if ds == "synthetic":
                            C.info(f"Table II synthetic Holm p {key}", f"{p_adj:.3g} vs paper {PAPER_SYNTHETIC_P[key]}")
                trows += fam
            print(f"  done {ds}/{backend}")

    S = pd.DataFrame(srows)
    S.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(trows).to_csv(out / "paired_tests.csv", index=False)
    if not args.skip_real:
        t3 = []
        for ds in [*FLIGHTS, "real_all"]:
            for v in ("cls", "mean_patch", "radial_3072", "multirot"):
                ex = S[(S.dataset == ds) & (S.backend == "exhaustive") & (S.variant == v)].iloc[0]
                pa = S[(S.dataset == ds) & (S.backend == "partitioned") & (S.variant == v)].iloc[0]
                t3.append(
                    {
                        "dataset": ds,
                        "variant": v,
                        "exhaustive_m": ex.median_m,
                        "exhaustive_ci": f"[{ex.median_ci_lo:.1f}, {ex.median_ci_hi:.1f}]",
                        "partitioned_m": pa.median_m,
                        "ratio": pa.median_m / ex.median_m,
                        "coarse_recall": pa.coarse_recall,
                        "exh_le_30m": ex.success_le_30m,
                        "exh_p90_m": ex.p90_m,
                        "exh_gt_500m": ex.fail_gt_500m,
                    }
                )
        pd.DataFrame(t3).to_csv(out / "table_iii_completion.csv", index=False)
    S[S.dataset.isin(["synthetic", "real_all"])].to_csv(out / "table_pooling_baselines.csv", index=False)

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

    view = S[S.dataset.isin(["synthetic", "real_all"])]
    print(
        "\n" + view.pivot_table(index="variant", columns=["dataset", "backend"], values="median_m").round(2).to_string()
    )
    print(f"\nOutputs in {out}")
    if C.failed:
        print(f"\n{len(C.failed)} check(s) failed: {C.failed}")
        if not args.ignore_paper_check:
            sys.exit(2)


if __name__ == "__main__":
    main()
