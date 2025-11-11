import argparse
from pathlib import Path
import numpy as np
import rasterio as rio
from rasterio.windows import Window
from PIL import Image
import pandas as pd

def percentile_stretch(arr):
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    out = np.zeros_like(arr, dtype=np.uint8)
    for i in range(arr.shape[-1]):
        band = arr[...,i]
        valid = np.isfinite(band)
        if not valid.any():
            out[...,i] = 0
            continue
        p2, p98 = np.percentile(band[valid], [2,98])
        if p98 <= p2: p98 = p2 + 1e-6
        out[...,i] = np.clip((band - p2) / (p98 - p2), 0, 1) * 255.0
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile_px", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    args = ap.parse_args()

    tif = Path(args.tif)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    with rio.open(tif) as ds:
        H, W = ds.height, ds.width
        step = max(1, args.tile_px - args.overlap)
        rows = []
        for y0 in range(0, H, step):
            for x0 in range(0, W, step):
                h = min(args.tile_px, H - y0)
                w = min(args.tile_px, W - x0)
                if h <= 0 or w <= 0:
                    continue
                win = Window(x0, y0, w, h)
                tile = ds.read(window=win, out_dtype="float32")
                tile = np.transpose(tile, (1,2,0))
                img = percentile_stretch(tile)
                fname = f"tile_{x0:06d}_{y0:06d}.png"
                Image.fromarray(img).save(out / fname)
                rows.append({
                    "tile": fname, "x0": x0, "y0": y0, "w_tile": w, "h_tile": h,
                    "crs": str(ds.crs) if ds.crs else "",
                    "transform": ",".join(str(v) for v in ds.transform[:6])
                })
        pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
        print(f"Tiled {len(rows)} patches to {out}")

if __name__ == "__main__":
    main()
