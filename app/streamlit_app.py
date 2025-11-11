import os
import sys
import shutil
import subprocess
from pathlib import Path
import pandas as pd
import streamlit as st

try:
    from ultralytics import YOLO
    _HAS_YOLO = True
except Exception:
    _HAS_YOLO = False

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "workspace"
TILES_DIR = WORKSPACE / "tiles_streamlit"
PRED_ROOT = ROOT / "runs" / "detect"

st.set_page_config(page_title="Sapling Counter (YOLOv8)", layout="wide")
st.title("🌱 Sapling Counter — YOLOv8")
st.caption("Unggah orthomosaic GeoTIFF ➜ tile otomatis ➜ deteksi ➜ ekspor GeoJSON/CSV.")

with st.sidebar:
    st.header("⚙️ Pengaturan")
    model_path = st.text_input("Model weights (.pt)", value=str((ROOT / "weights" / "best.pt")))
    imgsz = st.number_input("Image size (inference)", value=1024, min_value=320, max_value=4096, step=64)
    conf = st.slider("Confidence", 0.05, 0.95, 0.40, 0.01)
    iou = st.slider("IOU", 0.05, 0.95, 0.60, 0.01)
    tile_px = st.number_input("Tile size (px)", value=1024, min_value=320, max_value=4096, step=64)
    overlap = st.number_input("Overlap (px)", value=128, min_value=0, max_value=512, step=16)
    device = st.selectbox("Device", options=["auto", "cpu", "0"], index=0)

st.subheader("1) Pilih Orthomosaic GeoTIFF")
up = st.file_uploader("Drag & drop file di sini", type=["tif", "tiff"])
if up:
    up_path = WORKSPACE / "uploaded_ortho.tif"
    up_path.parent.mkdir(parents=True, exist_ok=True)
    with open(up_path, "wb") as f:
        f.write(up.getbuffer())
    st.info(f"Diunggah: {up.name} ({up.size/1e6:.1f} MB) ➜ {up_path}")

if st.button("🧩 Tile Orthomosaic", disabled=not up):
    WORKSPACE.mkdir(exist_ok=True, parents=True)
    TILES_DIR.mkdir(exist_ok=True, parents=True)
    shutil.rmtree(TILES_DIR, ignore_errors=True)
    TILES_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(ROOT / "scripts" / "tile_ortho.py"),
        "--tif", str(WORKSPACE / "uploaded_ortho.tif"),
        "--out", str(TILES_DIR),
        "--tile_px", str(int(tile_px)),
        "--overlap", str(int(overlap))
    ]
    try:
        subprocess.run(cmd, check=True)
        st.success("Tiling selesai.")
        st.session_state["tiles_ready"] = True
    except subprocess.CalledProcessError as e:
        st.error(f"Gagal tiling: {e}")

st.subheader("2) Deteksi & Ekspor")
if st.button("▶️ Run Detection"):
    if not (TILES_DIR.exists() and any(TILES_DIR.glob("*.png"))):
        st.error("Tiles belum dibuat. Jalankan 'Tile Orthomosaic' dulu.")
    else:
        project_dir = ROOT / "runs" / "detect"
        project_dir.mkdir(parents=True, exist_ok=True)
        try:
            if _HAS_YOLO:
                from pathlib import Path as _P
                if not _P(model_path).exists():
                    st.warning(f"Model {model_path} tidak ditemukan. Pakai 'yolov8n.pt'.")
                    model_path = "yolov8n.pt"
                model = YOLO(model_path)
                _ = model.predict(
                    source=str(TILES_DIR),
                    imgsz=int(imgsz),
                    conf=float(conf),
                    iou=float(iou),
                    device=None if device=="auto" else device,
                    save=True, save_txt=True, save_conf=True,
                    project=str(project_dir), name="predict", exist_ok=True, verbose=False
                )
                pred_dir = sorted(project_dir.glob("predict*"))[-1]
            else:
                cli = [
                    "yolo", "task=detect", "mode=predict",
                    f"model={model_path}", f"conf={conf}", f"iou={iou}",
                    f"imgsz={imgsz}", f"source={TILES_DIR}",
                    "save=True", "save_txt=True", "save_conf=True",
                    f"project={project_dir}", "name=predict", "exist_ok=True"
                ]
                subprocess.run(cli, check=True, shell=True)
                pred_dir = sorted(project_dir.glob("predict*"))[-1]
            st.success("Deteksi selesai.")
            st.session_state["pred_dir"] = str(pred_dir)
        except Exception as e:
            st.exception(e)

from pathlib import Path as _P2
pred_dir = _P2(st.session_state.get("pred_dir", "")) if "pred_dir" in st.session_state else None
if pred_dir and pred_dir.exists():
    st.write(f"Folder hasil deteksi: {pred_dir}")
    if st.button("🗺️ Buat GeoJSON & CSV"):
        out_geojson = WORKSPACE / "detections_streamlit.geojson"
        out_csv = WORKSPACE / "detections_streamlit.csv"
        cmd = [
            sys.executable, str(ROOT / "scripts" / "preds_to_geojson.py"),
            "--labels", str(pred_dir / "labels"),
            "--index", str(TILES_DIR / "index.csv"),
            "--out_geojson", str(out_geojson),
            "--out_csv", str(out_csv),
        ]
        import subprocess as sp
        stderr_log = WORKSPACE / "converter_stderr.log"
        with open(stderr_log, "w") as errf:
            ret = sp.run(cmd, stderr=errf)
        if ret.returncode == 0:
            st.success("Konversi selesai.")
            try:
                df = pd.read_csv(out_csv)
                st.dataframe(df.head(50))
                st.download_button("⬇️ Unduh GeoJSON", data=open(out_geojson,"rb").read(),
                                   file_name="detections.geojson", mime="application/geo+json")
                st.download_button("⬇️ Unduh CSV", data=open(out_csv,"rb").read(),
                                   file_name="detections.csv", mime="text/csv")
            except Exception as e:
                st.warning(f"Konversi ok, tapi pratinjau gagal: {e}")
        else:
            st.error("Konversi prediksi gagal (exit 1). Lihat log di bawah.")
            st.subheader("Konversi prediksi — STDERR")
            try:
                st.code((stderr_log.read_text() if stderr_log.exists() else ""), language="text")
            except Exception:
                pass

    if st.button("🖼️ Buat Overlay Full Image"):
        out_img = WORKSPACE / "full_overlay.png"
        cmd = [
            sys.executable, str(ROOT / "scripts" / "overlay_full.py"),
            "--tif", str(WORKSPACE / "uploaded_ortho.tif"),
            "--index", str(TILES_DIR / "index.csv"),
            "--labels", str(pred_dir / "labels"),
            "--out", str(out_img)
        ]
        try:
            subprocess.run(cmd, check=True)
            st.image(str(out_img), caption="Overlay detections (downscaled preview)")
            st.download_button("⬇️ Unduh Overlay PNG", data=open(out_img,"rb").read(),
                               file_name="full_overlay.png", mime="image/png")
        except subprocess.CalledProcessError as e:
            st.error(f"Gagal membuat overlay: {e}")
