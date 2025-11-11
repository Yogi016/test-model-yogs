import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import rasterio as rio

def load_index(idx_csv: Path):
    df = pd.read_csv(idx_csv)
    return df.set_index("tile")

def parse_label_file(p: Path):
    rows = []
    for line in p.read_text().strip().splitlines():
        ps = line.strip().split()
        if len(ps) < 5: continue
        cls = int(float(ps[0]))
        xc, yc, w, h = map(float, ps[1:5])
        conf = float(ps[5]) if len(ps) >= 6 else None
        rows.append((cls, xc, yc, w, h, conf))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    idx = load_index(Path(args.index))
    labels_dir = Path(args.labels)

    with rio.open(args.tif) as ds:
        bands = min(3, ds.count)
        arr = ds.read([1,2,3][:bands])
        if bands < 3:
            arr = np.vstack([arr]* (3//bands + 1))[:3]
        img = np.transpose(arr, (1,2,0)).astype("float32")
        out = np.zeros_like(img, dtype=np.uint8)
        for i in range(3):
            band = img[...,i]
            p2, p98 = np.percentile(band, [2,98])
            if p98 <= p2: p98 = p2 + 1e-6
            out[...,i] = np.clip((band - p2)/(p98 - p2), 0, 1)*255
        base = Image.fromarray(out.astype("uint8"))

    draw = ImageDraw.Draw(base, "RGBA")

    for txt in sorted(labels_dir.glob("*.txt")):
        tile_png = txt.stem + ".png"
        if tile_png not in idx.index: 
            continue
        rec = idx.loc[tile_png]
        x0, y0 = int(rec["x0"]), int(rec["y0"])
        w_tile, h_tile = int(rec["w_tile"]), int(rec["h_tile"])
        for (cls, xc, yc, w, h, conf) in parse_label_file(txt):
            cx = xc * w_tile + x0
            cy = yc * h_tile + y0
            bw = w * w_tile
            bh = h * h_tile
            x1, y1 = cx - bw/2, cy - bh/2
            x2, y2 = cx + bw/2, cy + bh/2
            draw.rectangle([x1, y1, x2, y2], outline=(0,170,255,255), width=2)
            if conf is not None:
                draw.text((x1+3, y1+3), f"tree {conf:.2f}", fill=(0,170,255,255))

    MAXW = 4096
    if base.width > MAXW:
        scale = MAXW / base.width
        base = base.resize((int(base.width*scale), int(base.height*scale)), Image.BILINEAR)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    base.save(args.out)

if __name__ == "__main__":
    main()
