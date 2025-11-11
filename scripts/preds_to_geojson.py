import argparse, json
from pathlib import Path
import pandas as pd

def load_index(idx_csv: Path):
    df = pd.read_csv(idx_csv)
    for c in ["x0","y0","w_tile","h_tile","tile"]:
        if c not in df.columns:
            raise KeyError(f"Kolom '{c}' tidak ada di index.csv")
    return df.set_index("tile")

def parse_label_file(p: Path):
    rows = []
    for line in p.read_text().strip().splitlines():
        ps = line.strip().split()
        if len(ps) < 5: 
            continue
        cls = int(float(ps[0]))
        xc, yc, w, h = map(float, ps[1:5])
        conf = float(ps[5]) if len(ps) >= 6 else None
        rows.append({"cls":cls, "xc":xc, "yc":yc, "w":w, "h":h, "conf":conf})
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out_geojson", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    idx = load_index(Path(args.index))
    feats, rows = [], []

    for txt in sorted(Path(args.labels).glob("*.txt")):
        tile_png = txt.stem + ".png"
        if tile_png not in idx.index:
            continue
        rec = idx.loc[tile_png]
        x0, y0 = int(rec["x0"]), int(rec["y0"])
        w_tile, h_tile = int(rec["w_tile"]), int(rec["h_tile"])
        transform = None
        if "transform" in rec and isinstance(rec["transform"], str):
            vals = [float(x) for x in str(rec["transform"]).split(",") if x]
            if len(vals) >= 6: transform = vals[:6]
        crs = str(rec.get("crs",""))

        for d in parse_label_file(txt):
            px = d["xc"] * w_tile + x0
            py = d["yc"] * h_tile + y0
            props = {
                "tile": tile_png, "file": txt.name,
                "cls": d["cls"], "conf": d["conf"],
                "x_px": px, "y_px": py,
                "w_px": d["w"] * w_tile, "h_px": d["h"] * h_tile,
                "crs": crs
            }
            geom = {"type":"Point","coordinates":[px, py]}
            if transform:
                a,b,c,d_,e,f = transform
                X = a*px + b*py + c
                Y = d_*px + e*py + f
                geom = {"type":"Point","coordinates":[X, Y]}
            feats.append({"type":"Feature","geometry":geom,"properties":props})
            rows.append(props)

    fc = {"type":"FeatureCollection","features":feats}
    Path(args.out_geojson).write_text(json.dumps(fc))
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)

if __name__ == "__main__":
    main()
