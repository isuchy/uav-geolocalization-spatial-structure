"""Offline evaluation on stored descriptors: query sets with ground truth,
tile catalogues, stored features and exact in-memory retrieval under the
exhaustive and the partitioned backend."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import latlon_to_epsg5514

FLIGHTS = ("flight_080m_01", "flight_100m_01", "flight_120m_01")
N_TILES = 3213
N_SYNTHETIC = 200
N_FRAMES = {"flight_080m_01": 359, "flight_100m_01": 380, "flight_120m_01": 365}


def l2n(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def pca_fit(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, float]:
    mu = x.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(x - mu, full_matrices=False)
    return mu, vt[:k].T, float((s[:k] ** 2).sum() / (s**2).sum())


def load_synthetic(queries_dir: Path) -> pd.DataFrame:
    s = pd.read_csv(Path(queries_dir) / "synthetic_queries.csv")
    if len(s) != N_SYNTHETIC:
        raise SystemExit(f"{queries_dir}: {len(s)} queries, expected {N_SYNTHETIC}")
    return pd.DataFrame(
        {
            "key": s["frame_path"].map(lambda p: Path(str(p)).name),
            "image_path": [str(Path(queries_dir) / fp) for fp in s["frame_path"]],
            "gt_x": s["gt_x"].astype(float),
            "gt_y": s["gt_y"].astype(float),
        }
    )


def load_flight(gt_csv: Path, frames_dir: Path | None = None) -> pd.DataFrame:
    g = pd.read_csv(gt_csv).sort_values("timestamp_video_s", kind="stable").reset_index(drop=True)
    xy = [latlon_to_epsg5514(float(r.lat), float(r.lon)) for r in g.itertuples()]
    out = pd.DataFrame(
        {
            "key": g["filename"].map(lambda p: Path(str(p)).name),
            "gt_x": [p[0] for p in xy],
            "gt_y": [p[1] for p in xy],
            "timestamp_video_s": g["timestamp_video_s"].astype(float),
        }
    )
    if frames_dir is not None:
        out.insert(1, "image_path", [str(Path(frames_dir) / f) for f in g["filename"]])
    return out


def load_query_sets(
    synthetic_dir: Path,
    gt_dir: Path,
    flights_dir: Path | None = None,
    names: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if names is None or "synthetic" in names:
        out["synthetic"] = load_synthetic(synthetic_dir)
    for fid in FLIGHTS:
        if names is not None and fid not in names:
            continue
        frames = Path(flights_dir) / fid / "frames" if flights_dir is not None else None
        q = load_flight(Path(gt_dir) / f"ground_truth_{fid}.csv", frames)
        if len(q) != N_FRAMES[fid]:
            raise SystemExit(f"{fid}: {len(q)} frames, expected {N_FRAMES[fid]}")
        out[fid] = q
    return out


def page_ids(cat: pd.DataFrame, page_size_m: float) -> np.ndarray:
    left = float(cat["raster_left"].iloc[0])
    top = float(cat["raster_top"].iloc[0])
    col = [int(math.floor((x - left) / page_size_m)) for x in cat["center_x"]]
    row = [int(math.floor((top - y) / page_size_m)) for y in cat["center_y"]]
    return np.array([f"p{r:04d}_{c:04d}" for r, c in zip(row, col)])


def load_catalogs(paths: list[str]) -> dict[str, pd.DataFrame]:
    cats: dict[str, pd.DataFrame] = {}
    for p in paths:
        cat = pd.read_csv(p)
        name = f"p{int(round(float(cat['page_size_m'].iloc[0])))}"
        cats[name] = cat
    return cats


class FeatureSet:
    """Arrays written by extract_features.py for one image set."""

    def __init__(self, features_dir: Path, name: str) -> None:
        d = Path(features_dir) / name
        progress = json.loads((d / "progress.json").read_text(encoding="utf-8"))
        self.keys = pd.read_csv(d / "keys.csv")
        if progress.get("n_done") != len(self.keys):
            raise SystemExit(f"{d}: extraction incomplete ({progress.get('n_done')}/{len(self.keys)})")
        self.dir = d
        self.tokens = np.load(d / "tokens_f16.npy", mmap_mode="r")
        self.arrays: dict[str, np.ndarray] = {}
        for k in ("cls", "mean_patch", "radial", "radial_rot"):
            if (d / f"{k}.npy").is_file():
                self.arrays[k] = np.load(d / f"{k}.npy").astype(np.float32)

    def __getitem__(self, k: str) -> np.ndarray:
        return self.arrays[k]

    def __contains__(self, k: str) -> bool:
        return k in self.arrays

    def same_order(self, keys: pd.Series) -> bool:
        return self.keys["key"].astype(str).tolist() == keys.astype(str).tolist()


class Retriever:
    """Exact inner-product retrieval over all tiles (exhaustive) or over the
    tiles of the top_pages pages whose mean descriptor is closest to the query
    (partitioned). A query of shape (n, A, D) is searched once per rotation and
    merged by the maximum score per tile."""

    def __init__(self, tiles: np.ndarray, page_of_tile: np.ndarray, top_pages: int, dtype=np.float32) -> None:
        self.dtype = dtype
        self.t = l2n(tiles).astype(dtype)
        self.pages = np.unique(page_of_tile)
        self.page_idx = np.searchsorted(self.pages, page_of_tile)
        self.p = l2n(np.vstack([self.t[self.page_idx == j].mean(axis=0) for j in range(len(self.pages))])).astype(dtype)
        self.k = top_pages
        self.member = np.stack([self.page_idx == j for j in range(len(self.pages))])

    def scores(self, q: np.ndarray, backend: str) -> tuple[np.ndarray, np.ndarray]:
        q = l2n(q).astype(self.dtype)
        if q.ndim == 2:
            q = q[:, None, :]
        best = np.full((q.shape[0], self.t.shape[0]), -np.inf, self.dtype)
        selected = np.zeros((q.shape[0], len(self.pages)), bool)
        for a in range(q.shape[1]):
            s = q[:, a, :] @ self.t.T
            if backend == "partitioned":
                sel = np.argsort(-(q[:, a, :] @ self.p.T), axis=1, kind="stable")[:, : self.k]
                mask = np.zeros_like(selected)
                np.put_along_axis(mask, sel, True, axis=1)
                selected |= mask
                allowed = mask.astype(np.float32) @ self.member.astype(np.float32) > 0
                s = np.where(allowed, s, -np.inf)
            best = np.maximum(best, s)
        return best, selected

    def top1(self, q: np.ndarray, backend: str) -> np.ndarray:
        return np.argmax(self.scores(q, backend)[0], axis=1)

    def coarse_recall(self, q: np.ndarray) -> float:
        ex = self.top1(q, "exhaustive")
        _, sel = self.scores(q, "partitioned")
        return float(np.mean(sel[np.arange(len(ex)), self.page_idx[ex]]))


class Checks:
    def __init__(self) -> None:
        self.items: dict[str, object] = {}
        self.failed: list[str] = []

    def check(self, name: str, ok: bool, detail: object) -> None:
        self.items[name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            self.failed.append(name)

    def info(self, name: str, detail: object) -> None:
        self.items[name] = {"ok": None, "detail": detail}
        print(f"[INFO] {name}: {detail}")

    def write(self, path: Path) -> None:
        self.items["_failed"] = self.failed
        Path(path).write_text(json.dumps(self.items, indent=2, default=str), encoding="utf-8")
