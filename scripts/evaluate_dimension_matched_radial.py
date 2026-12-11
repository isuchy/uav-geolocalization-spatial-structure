#!/usr/bin/env python3
"""Evaluate dimension-matched variants of the radial descriptor on stored
features, under exhaustive retrieval and partitioned retrieval for every
catalogue given in --catalog-csv.

Variants, all L2-normalised and derived only from the radial vectors except
the references cls and mean_patch:
  radial_3072      the radial descriptor
  radial_rp384     Gaussian random projection to 384 dimensions (seeded)
  radial_pca384    PCA to 384 dimensions fitted on the map tiles only
  radial_bin8x48   per-annulus PCA to 48 dimensions (map tiles only), concatenated
  radial_meanbins  annuli weighted by their token count and summed, which equals
                   mean-patch by construction
  radial_tokw3072  annuli scaled by the square root of their token share
No query or ground truth is used to fit a projection.

Writes summary.csv, paired_tests.csv (every derived variant against cls and
radial_3072: Wilcoxon with Holm correction, exact McNemar at --tolerance-m,
bootstrap interval of the difference of medians), per_query_<dataset>_<run>.csv,
sanity_checks.json and run_manifest.json."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from uavloc.offline import (  # noqa: E402
    FLIGHTS,
    N_TILES,
    Checks,
    FeatureSet,
    Retriever,
    l2n,
    load_catalogs,
    load_query_sets,
    page_ids,
    pca_fit,
)
from uavloc.stats import Bootstrap, holm, mcnemar_exact, wilcoxon_p  # noqa: E402

DIM = 384
EXPECTED_PAGES = {"p2048": 6, "p1000": 20, "p600": 63}
PAPER = {
    ("synthetic", "partitioned_p2048_k3", "cls"): 42.26,
    ("synthetic", "partitioned_p2048_k3", "radial_3072"): 51.22,
    ("synthetic", "exhaustive", "cls"): 32.60,
    ("synthetic", "exhaustive", "radial_3072"): 35.65,
    ("flight_080m_01", "exhaustive", "cls"): 250.0,
    ("flight_100m_01", "exhaustive", "cls"): 127.5,
    ("flight_120m_01", "exhaustive", "cls"): 68.7,
    ("flight_080m_01", "exhaustive", "radial_3072"): 614.2,
    ("flight_100m_01", "exhaustive", "radial_3072"): 939.4,
    ("flight_120m_01", "exhaustive", "radial_3072"): 1075.5,
    ("flight_080m_01", "partitioned_p2048_k3", "cls"): 461.1,
    ("flight_100m_01", "partitioned_p2048_k3", "cls"): 615.7,
    ("flight_120m_01", "partitioned_p2048_k3", "cls"): 575.9,
    ("flight_080m_01", "partitioned_p2048_k3", "radial_3072"): 1680.1,
    ("flight_100m_01", "partitioned_p2048_k3", "radial_3072"): 1664.0,
    ("flight_120m_01", "partitioned_p2048_k3", "radial_3072"): 1948.4,
    ("synthetic", "partitioned_p2048_k3", "radial_meanbins"): 41.78,
    ("synthetic", "exhaustive", "radial_meanbins"): 32.75,
    ("synthetic", "partitioned_p2048_k3", "mean_patch"): 41.78,
    ("synthetic", "exhaustive", "mean_patch"): 32.75,
    ("real_all", "partitioned_p2048_k3", "cls"): 566.2,
    ("real_all", "partitioned_p2048_k3", "radial_3072"): 1756.8,
    ("real_all", "partitioned_p2048_k3", "radial_meanbins"): 1271.2,
    ("real_all", "partitioned_p2048_k3", "mean_patch"): 1271.2,
    ("synthetic", "partitioned_p2048_k1", "cls"): 1130.63,
    ("synthetic", "partitioned_p2048_k1", "radial_3072"): 1294.65,
    ("synthetic", "partitioned_p2048_k2", "cls"): 51.02,
    ("synthetic", "partitioned_p2048_k2", "radial_3072"): 97.00,
    ("synthetic", "partitioned_p1000_k3", "cls"): 46.05,
    ("synthetic", "partitioned_p1000_k3", "radial_3072"): 66.83,
    ("synthetic", "partitioned_p1000_k5", "cls"): 41.13,
    ("synthetic", "partitioned_p1000_k5", "radial_3072"): 48.27,
    ("synthetic", "partitioned_p1000_k10", "cls"): 34.06,
    ("synthetic", "partitioned_p1000_k10", "radial_3072"): 39.16,
    ("synthetic", "partitioned_p600_k9", "cls"): 41.90,
    ("synthetic", "partitioned_p600_k9", "radial_3072"): 53.40,
    ("synthetic", "partitioned_p600_k16", "cls"): 37.81,
    ("synthetic", "partitioned_p600_k16", "radial_3072"): 44.15,
    ("synthetic", "partitioned_p600_k32", "cls"): 33.89,
    ("synthetic", "partitioned_p600_k32", "radial_3072"): 38.07,
}
PAPER_TOL_M = 0.6
VARIANTS = [
    "cls",
    "radial_3072",
    "radial_rp384",
    "radial_pca384",
    "radial_bin8x48",
    "radial_meanbins",
    "radial_tokw3072",
]


def radial_bin_counts(grid: int, bins: int) -> np.ndarray:
    r, c = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    ctr = (grid - 1) / 2.0
    rho = np.sqrt((r - ctr) ** 2 + (c - ctr) ** 2)
    beta = np.minimum(np.floor(rho / rho.max() * bins).astype(int), bins - 1)
    return np.bincount(beta.ravel(), minlength=bins)


def parse_top_pages(spec: str, configs: list[str]) -> dict[str, int]:
    spec = spec.strip()
    if "=" not in spec:
        return {c: int(spec) for c in configs}
    out = {}
    for part in spec.split(","):
        k, v = part.split("=")
        out[k.strip()] = int(v)
    missing = [c for c in configs if c not in out]
    if missing:
        raise SystemExit(f"--top-pages has no value for {missing}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features-dir", required=True)
    p.add_argument("--catalog-csv", nargs="+", required=True)
    p.add_argument("--queries-dir", required=True)
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--top-pages", default="3", help="k_p for every catalogue ('3') or per catalogue ('p2048=3,p1000=10,p600=32')"
    )
    p.add_argument("--tolerance-m", type=float, default=30.0)
    p.add_argument("--fail-m", type=float, default=500.0)
    p.add_argument("--block-frames", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--radial-bins", type=int, default=8)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--skip-real", action="store_true")
    p.add_argument("--ignore-paper-check", action="store_true")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    feat = Path(args.features_dir)
    C = Checks()
    R = args.radial_bins

    cats = load_catalogs(args.catalog_csv)
    configs = list(cats)
    top_pages = parse_top_pages(args.top_pages, configs)
    T = FeatureSet(feat, "tiles")
    tile_ids = T.keys["tile_id"].to_numpy(np.int64)
    if len(tile_ids) != N_TILES:
        raise SystemExit(f"{len(tile_ids)} tile features, expected {N_TILES}")
    for c, cat in cats.items():
        C.check(
            f"catalogue {c} page_id recomputable",
            bool(np.all(page_ids(cat, float(cat["page_size_m"].iloc[0])) == cat["page_id"].astype(str))),
            c,
        )
        C.check(
            f"catalogue {c} pages",
            cat["page_id"].nunique() == EXPECTED_PAGES.get(c, cat["page_id"].nunique()),
            f"{cat['page_id'].nunique()} pages",
        )
        C.check(
            f"catalogue {c} tiles == tile features",
            np.array_equal(cat["tile_id"].to_numpy(np.int64), tile_ids),
            f"{len(cat)} tiles",
        )
    first = cats[configs[0]].set_index("tile_id")
    tile_xy = first.loc[tile_ids, ["center_x", "center_y"]].to_numpy(float)
    page_of_tile = {c: cats[c].set_index("tile_id").loc[tile_ids, "page_id"].astype(str).to_numpy() for c in configs}

    counts = radial_bin_counts(32, R)
    w = counts / counts.sum()
    C.check("bin token counts", counts[0] == 24 and counts.sum() == 1024, counts.tolist())

    def blocks_of(x: np.ndarray) -> list[np.ndarray]:
        return [x[:, b * DIM : (b + 1) * DIM] for b in range(R)]

    t_rad, t_cls, t_mean = T["radial"], T["cls"], T["mean_patch"]
    nz = np.array([np.linalg.norm(b, axis=1).min() for b in blocks_of(t_rad)])
    C.check("all radial blocks non-zero", bool((nz > 0).all()), np.round(nz, 4).tolist())
    rec = l2n(sum(w[b] * blk for b, blk in enumerate(blocks_of(t_rad))))
    cos = np.sum(rec * l2n(t_mean), axis=1)
    C.check(
        "radial -> mean-patch identity (tiles)",
        cos.min() > 0.999,
        f"cos min {cos.min():.6f}, median {np.median(cos):.6f}",
    )

    rng = np.random.default_rng(args.seed)
    G = rng.standard_normal((R * DIM, args.dim)) / np.sqrt(args.dim)
    mu_p, V_p, evr_p = pca_fit(l2n(t_rad), args.dim)
    bin_pca = [pca_fit(blk, args.dim // R) for blk in blocks_of(l2n(t_rad))]
    C.info(
        "pca explained variance",
        {
            "pca384_global": round(evr_p, 4),
            "bin8x48_per_bin": [round(e, 4) for _, _, e in bin_pca],
        },
    )

    def build(name: str, rad: np.ndarray, cls: np.ndarray, mean: np.ndarray) -> np.ndarray:
        rad = l2n(rad)
        if name == "cls":
            return l2n(cls)
        if name == "mean_patch":
            return l2n(mean)
        if name == "radial_3072":
            return rad
        if name == "radial_rp384":
            return l2n(rad @ G)
        if name == "radial_pca384":
            return l2n((rad - mu_p) @ V_p)
        if name == "radial_bin8x48":
            return l2n(np.hstack([(blk - mu) @ V for blk, (mu, V, _) in zip(blocks_of(rad), bin_pca)]))
        if name == "radial_meanbins":
            return l2n(sum(w[b] * blk for b, blk in enumerate(blocks_of(rad))))
        if name == "radial_tokw3072":
            return l2n(np.hstack([np.sqrt(w[b]) * blk for b, blk in enumerate(blocks_of(rad))]))
        raise ValueError(name)

    all_variants = VARIANTS + ["mean_patch"]
    dims = {v: DIM for v in all_variants}
    dims.update(
        {
            "radial_3072": R * DIM,
            "radial_tokw3072": R * DIM,
            "radial_rp384": args.dim,
            "radial_pca384": args.dim,
            "radial_bin8x48": args.dim,
        }
    )
    tile_vecs = {v: build(v, t_rad, t_cls, t_mean) for v in all_variants}
    retrievers = {
        (c, v): Retriever(tile_vecs[v], page_of_tile[c], top_pages[c], dtype=np.float64)
        for c in configs
        for v in all_variants
    }
    flat = {v: retrievers[(configs[0], v)] for v in all_variants}

    names = ["synthetic"] + ([] if args.skip_real else list(FLIGHTS))
    qsets = load_query_sets(Path(args.queries_dir), Path(args.gt_dir), names=names)
    datasets: dict[str, dict] = {}
    for name in names:
        S = FeatureSet(feat, name)
        ref = qsets[name]
        C.check(f"{name} features in ground-truth order", S.same_order(ref["key"]), f"n={len(ref)}")
        rec = l2n(sum(w[b] * blk for b, blk in enumerate(blocks_of(l2n(S["radial"])))))
        cos = np.sum(rec * l2n(S["mean_patch"]), axis=1)
        C.check(
            f"radial -> mean-patch identity (queries, {name})",
            cos.min() > 0.999,
            f"cos min {cos.min():.6f}, median {np.median(cos):.6f}",
        )
        blocks = (
            None if name == "synthetic" else np.array([f"{name}_{r // args.block_frames:03d}" for r in range(len(ref))])
        )
        datasets[name] = {
            "rad": S["radial"],
            "cls": S["cls"],
            "mean": S["mean_patch"],
            "gt": ref[[c for c in ("key", "gt_x", "gt_y", "timestamp_video_s") if c in ref]].copy(),
            "blocks": blocks,
        }
    if not args.skip_real:
        datasets["real_all"] = {
            k: (
                pd.concat([datasets[f]["gt"] for f in FLIGHTS], ignore_index=True)
                if k == "gt"
                else np.concatenate([datasets[f][k] for f in FLIGHTS])
            )
            for k in ("rad", "cls", "mean", "gt", "blocks")
        }

    runs = [("exhaustive", "flat")] + [("partitioned", c) for c in configs]
    summary_rows, test_rows = [], []
    tol = args.tolerance_m
    for ds, d in datasets.items():
        gxy = d["gt"][["gt_x", "gt_y"]].to_numpy(float)
        boot = Bootstrap(len(gxy), args.n_boot, args.seed, blocks=d["blocks"])
        qvecs = {v: build(v, d["rad"], d["cls"], d["mean"]) for v in all_variants}
        for backend, cfg in runs:
            label = "exhaustive" if backend == "exhaustive" else f"partitioned_{cfg}_k{top_pages[cfg]}"
            err, top = {}, {}
            for v in all_variants:
                ret = flat[v] if backend == "exhaustive" else retrievers[(cfg, v)]
                ti = ret.top1(qvecs[v], backend)
                top[v] = tile_ids[ti]
                err[v] = np.linalg.norm(tile_xy[ti] - gxy, axis=1)
                lo, hi = boot.ci(np.median, [err[v]])
                row = {
                    "dataset": ds,
                    "backend": backend,
                    "index_config": cfg,
                    "page_size_m": float(cats[cfg]["page_size_m"].iloc[0]) if backend == "partitioned" else np.nan,
                    "n_pages": len(ret.pages) if backend == "partitioned" else np.nan,
                    "top_pages": top_pages[cfg] if backend == "partitioned" else np.nan,
                    "variant": v,
                    "dim": dims[v],
                    "n": len(err[v]),
                    "median_m": np.median(err[v]),
                    "median_ci_lo": lo,
                    "median_ci_hi": hi,
                    "p90_m": np.percentile(err[v], 90),
                    "mean_m": err[v].mean(),
                    f"success_le_{int(tol)}m": np.mean(err[v] <= tol),
                    f"fail_gt_{int(args.fail_m)}m": np.mean(err[v] > args.fail_m),
                }
                if backend == "partitioned":
                    row["coarse_recall"] = ret.coarse_recall(qvecs[v])
                summary_rows.append(row)
                ref_m = PAPER.get((ds, label, v))
                if ref_m is not None:
                    C.check(
                        f"paper median {ds}/{label}/{v}",
                        abs(np.median(err[v]) - ref_m) <= PAPER_TOL_M,
                        f"{np.median(err[v]):.2f} m vs {ref_m} m",
                    )
            agree = float(np.mean(top["mean_patch"] == top["radial_meanbins"]))
            C.check(f"top-1 mean_patch == radial_meanbins {ds}/{label}", agree >= 0.98, f"agreement {agree:.4f}")
            pq = d["gt"].copy()
            for v in all_variants:
                pq[f"err_{v}"] = err[v]
                pq[f"tile_{v}"] = top[v]
            suffix = "exhaustive" if backend == "exhaustive" else f"partitioned_{cfg}"
            pq.to_csv(out / f"per_query_{ds}_{suffix}.csv", index=False)

            fam = []
            for a, b in [(v, r) for v in VARIANTS[2:] for r in ("cls", "radial_3072")]:
                na, nb, p_mc = mcnemar_exact(err[a] <= tol, err[b] <= tol)
                lo, hi = boot.ci(lambda x, y: np.median(x) - np.median(y), [err[a], err[b]])
                fam.append(
                    {
                        "dataset": ds,
                        "backend": backend,
                        "index_config": cfg,
                        "a": a,
                        "b": b,
                        "median_a": np.median(err[a]),
                        "median_b": np.median(err[b]),
                        "diff_median_ci_lo": lo,
                        "diff_median_ci_hi": hi,
                        "wilcoxon_p": wilcoxon_p(err[a], err[b]),
                        "mcnemar_a_only": na,
                        "mcnemar_b_only": nb,
                        "mcnemar_p": p_mc,
                        "top1_agreement": float(np.mean(top[a] == top[b])),
                    }
                )
            for r, p_adj in zip(fam, holm([r["wilcoxon_p"] for r in fam])):
                r["wilcoxon_p_holm"] = p_adj
            test_rows += fam
            print(f"  done {ds}/{backend}/{cfg}")

    s = pd.DataFrame(summary_rows)
    s.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(test_rows).to_csv(out / "paired_tests.csv", index=False)
    C.write(out / "sanity_checks.json")
    (out / "run_manifest.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "args": vars(args),
                "top_pages": top_pages,
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    s["run"] = np.where(s["backend"] == "exhaustive", "flat", "part_" + s["index_config"])
    view = s[s["dataset"].isin(["synthetic", "real_all"])]
    print("\n" + view.pivot_table(index="variant", columns=["dataset", "run"], values="median_m").round(2).to_string())
    print(f"\nOutputs in {out}")
    if C.failed:
        print(f"\n{len(C.failed)} check(s) failed: {C.failed}")
        if not args.ignore_paper_check:
            sys.exit(2)


if __name__ == "__main__":
    main()
