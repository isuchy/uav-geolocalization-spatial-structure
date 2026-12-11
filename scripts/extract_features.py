#!/usr/bin/env python3
"""Extract stored features for the offline analyses.

One forward pass of the frozen backbone per image, with the preprocessing of
extract_descriptors.py and the evaluation scripts. For every image the script
stores the raw patch tokens (float16) and the CLS, mean-patch and radial
descriptors (float32); for queries also the radial descriptors of the image
rotated by 0, 90, 180 and 270 degrees. Sets: tiles (catalogue order), the
synthetic queries and the three flights (ground-truth time order). The run is
resumable; each set is written to --out-dir/<set>/."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image
from rasterio.windows import Window
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from uavloc.descriptors import DescriptorExtractor, _radial_pool  # noqa: E402
from uavloc.offline import FLIGHTS, N_TILES, load_query_sets  # noqa: E402

GRID = 32
DIM = 384
ANGLES = (0, 90, 180, 270)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raster", required=True)
    p.add_argument("--catalog-csv", required=True)
    p.add_argument("--queries-dir", required=True)
    p.add_argument("--gt-dir", required=True)
    p.add_argument("--flights-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sets", nargs="+", default=["tiles", "synthetic", *FLIGHTS])
    p.add_argument("--model-name", default="facebook/dinov3-vits16-pretrain-lvd1689m")
    p.add_argument("--input-size", type=int, default=512)
    p.add_argument("--radial-bins", type=int, default=8)
    p.add_argument("--tile-batch", type=int, default=8)
    p.add_argument("--query-batch", type=int, default=1)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--hf-token",
        default=None,
        help=(
            "Hugging Face access token for gated DINOv3 models. "
            "If omitted, falls back to the HF_TOKEN environment variable "
            "or to ~/.cache/huggingface/token written by `huggingface-cli login`."
        ),
    )
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bins = args.radial_bins
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    if args.threads:
        torch.set_num_threads(args.threads)
    processor = AutoImageProcessor.from_pretrained(args.model_name, token=args.hf_token)
    model = AutoModel.from_pretrained(args.model_name, torch_dtype=torch.float32, token=args.hf_token).to(device).eval()
    ext = DescriptorExtractor(model=model, strategy="radial", radial_bins=bins)

    def forward(pv: torch.Tensor):
        hidden = model(pixel_values=pv).last_hidden_state
        cls, patches = ext._split_tokens(hidden)
        gh, gw = ext._infer_grid(patches.shape[1], pv)
        patches = patches[:, : gh * gw, :]
        d_cls = F.normalize(cls, p=2, dim=-1)
        d_mean = F.normalize(F.normalize(patches, p=2, dim=-1).mean(dim=1), p=2, dim=-1)
        d_rad = _radial_pool(patches, gh, gw, bins)
        return d_cls, d_mean, d_rad, patches

    def preprocess(images: list[Image.Image]) -> torch.Tensor:
        inputs = processor(
            images=images,
            return_tensors="pt",
            do_resize=True,
            size={"height": args.input_size, "width": args.input_size},
        )
        return inputs["pixel_values"].to(device)

    def open_set(name: str, keys: pd.DataFrame, is_query: bool):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        n = len(keys)
        prog = d / "progress.json"
        resume = prog.is_file()
        state = json.loads(prog.read_text(encoding="utf-8")) if resume else {"n_done": 0}
        if resume:
            old = pd.read_csv(d / "keys.csv")
            if old["key"].astype(str).tolist() != keys["key"].astype(str).tolist():
                raise SystemExit(f"{d}: stored keys differ from the current inputs; delete the directory to restart")
        else:
            keys.to_csv(d / "keys.csv", index=False)
        mode = "r+" if resume else "w+"
        arr = {
            "tokens": np.lib.format.open_memmap(
                d / "tokens_f16.npy", mode=mode, dtype=np.float16, shape=(n, GRID * GRID, DIM)
            ),
            "cls": np.lib.format.open_memmap(d / "cls.npy", mode=mode, dtype=np.float32, shape=(n, DIM)),
            "mean_patch": np.lib.format.open_memmap(d / "mean_patch.npy", mode=mode, dtype=np.float32, shape=(n, DIM)),
            "radial": np.lib.format.open_memmap(d / "radial.npy", mode=mode, dtype=np.float32, shape=(n, bins * DIM)),
        }
        if is_query:
            arr["radial_rot"] = np.lib.format.open_memmap(
                d / "radial_rot.npy", mode=mode, dtype=np.float32, shape=(n, len(ANGLES), bins * DIM)
            )
        return arr, state, prog

    def run_set(name: str, keys: pd.DataFrame, loader, batch: int, is_query: bool) -> None:
        arr, state, prog = open_set(name, keys, is_query)
        n = len(keys)
        if state["n_done"] >= n:
            print(f"{name}: complete ({n})")
            return
        start = state["n_done"]
        for s in tqdm(
            range(start, n, batch), desc=f"extract {name}", initial=start // batch, total=math.ceil(n / batch)
        ):
            e = min(s + batch, n)
            pv = preprocess([loader(i) for i in range(s, e)])
            with torch.inference_mode():
                c, m, r, tok = forward(pv)
                arr["cls"][s:e] = c.float().cpu().numpy()
                arr["mean_patch"][s:e] = m.float().cpu().numpy()
                arr["radial"][s:e] = r.float().cpu().numpy()
                arr["tokens"][s:e] = tok.float().cpu().numpy().astype(np.float16)
                if is_query:
                    rots = []
                    for ang in ANGLES:
                        k = (ang // 90) % 4
                        x = pv if k == 0 else torch.rot90(pv, k=k, dims=(-2, -1)).contiguous()
                        rots.append(r if k == 0 else forward(x)[2])
                    arr["radial_rot"][s:e] = torch.stack(rots, dim=1).float().cpu().numpy()
            if (e - start) % (batch * 25) == 0 or e == n:
                for a in arr.values():
                    a.flush()
                prog.write_text(json.dumps({"n_done": e}), encoding="utf-8")
        for a in arr.values():
            a.flush()
        prog.write_text(
            json.dumps({"n_done": n, "finished_utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8"
        )

    if "tiles" in args.sets:
        cat = pd.read_csv(args.catalog_csv)
        if len(cat) != N_TILES:
            raise SystemExit(f"catalogue has {len(cat)} tiles, expected {N_TILES}")
        keys = pd.DataFrame({"key": cat["tile_id"].astype(int), "tile_id": cat["tile_id"].astype(int)})
        with rasterio.open(args.raster) as src:

            def load_tile(i: int) -> Image.Image:
                rec = cat.iloc[i]
                win = Window(
                    int(rec["window_col_off"]),
                    int(rec["window_row_off"]),
                    int(rec["window_width"]),
                    int(rec["window_height"]),
                )
                a = np.moveaxis(src.read([1, 2, 3], window=win), 0, -1)
                if a.dtype != np.uint8:
                    a = np.clip(a, 0, 255).astype(np.uint8)
                return Image.fromarray(a, mode="RGB")

            run_set("tiles", keys, load_tile, args.tile_batch, is_query=False)

    wanted = [s for s in args.sets if s != "tiles"]
    if wanted:
        sets = load_query_sets(Path(args.queries_dir), Path(args.gt_dir), Path(args.flights_dir), wanted)
        for name, q in sets.items():
            paths = q["image_path"].tolist()
            keys = q.drop(columns="image_path")
            run_set(name, keys, lambda i, ps=paths: Image.open(ps[i]).convert("RGB"), args.query_batch, is_query=True)

    (out / "extract_manifest.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "model_name": args.model_name,
                "input_size": args.input_size,
                "radial_bins": bins,
                "device": str(device),
                "angles": list(ANGLES),
                "sets": args.sets,
                "torch": torch.__version__,
                "python": sys.version,
                "platform": platform.platform(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Features in {out}")


if __name__ == "__main__":
    main()
