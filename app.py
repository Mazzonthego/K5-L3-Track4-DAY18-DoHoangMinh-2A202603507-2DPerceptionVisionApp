#!/usr/bin/env python3
"""App Streamlit: tim bong, phat hien doan bong ngoai cuoc, cat bot video.

    streamlit run app.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cut_video import cut          # noqa: E402
from detect_video import process   # noqa: E402

DATA = Path(os.environ.get("LAB18_DATA", "/home/lenovo/lab18/data"))
DEFAULT_MODEL = "models/best.pt"
DEFAULT_VIDEO = DATA / "raw_match.mp4"
DEMO = ROOT / "docs" / "demo"

st.set_page_config(page_title="Bong da: loc bong ngoai cuoc", page_icon="⚽", layout="wide")


@st.cache_resource
def load_model(path: str) -> YOLO:
    return YOLO(path)


def download_youtube(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "yt_dlp", "-f", "bv*[height<=720][ext=mp4]+ba/b[height<=720]",
           "--merge-output-format", "mp4", "-o", str(out_dir / "youtube_%(id)s.%(ext)s"), url]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr else "yt-dlp loi")
    files = sorted(out_dir.glob("youtube_*.mp4"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise RuntimeError("khong tai duoc video")
    return files[-1]


def load_saved_demo() -> dict | None:
    """Mo lai ket qua da luu trong docs/demo (dung khi chup anh demo)."""
    seg = DEMO / "segments.json"
    if not seg.exists():
        return None
    data = json.loads(seg.read_text(encoding="utf-8"))
    return {"summary": data.get("summary", {}), "segments": str(seg),
            "timeline": str(DEMO / "timeline.csv"),
            "stills": str(DEMO / "stills"),
            "cut": {"out": str(DEMO / "demo-cut.mp4")}, "video": str(DEFAULT_VIDEO)}


def main() -> None:
    st.title("⚽ Lọc bóng ngoài cuộc")
    st.caption("YOLO nhận diện bóng từng frame → dựng timeline trong/ngoài cuộc → cắt bớt phần "
               "bóng ngoài sân, bóng chết, mất bóng lâu. Chạy trên CPU.")

    with st.sidebar:
        st.header("Nguồn video")
        mode = st.radio("Chọn nguồn", ["Video có sẵn trên máy", "Tải từ YouTube", "Tải file lên"])
        video_path, upload = None, None
        if mode == "Video có sẵn trên máy":
            video_path = st.text_input("Đường dẫn video", str(DEFAULT_VIDEO))
        elif mode == "Tải từ YouTube":
            url = st.text_input("Link YouTube", "https://youtu.be/U9XsE1fFYm4")
        else:
            upload = st.file_uploader("Chọn .mp4", type=["mp4", "mov", "mkv"])

        st.header("Tham số")
        model_path = st.text_input("Model", DEFAULT_MODEL)
        imgsz = st.select_slider("imgsz", [512, 640, 768, 960, 1280], value=960)
        conf = st.slider("conf", 0.05, 0.8, 0.10, 0.05)
        fps = st.slider("Tần suất lấy mẫu (fps)", 0.5, 4.0, 2.0, 0.5)
        max_min = st.slider("Chỉ xử lý N phút đầu (0 = cả video)", 0, 30, 3)
        with st.expander("Ngưỡng quyết định"):
            lost = st.slider("Mất bóng liên tục (giây)", 2.0, 30.0, 8.0, 1.0)
            static = st.slider("Bóng đứng yên (giây)", 3.0, 60.0, 10.0, 1.0)
            min_cut = st.slider("Đoạn tối thiểu để cắt (giây)", 3.0, 60.0, 10.0, 1.0)
            pad = st.slider("Giữ thêm 2 đầu (giây)", 0.0, 6.0, 2.0, 0.5)
            max_ball_px = st.slider("Bỏ box rộng hơn (px, 0 = tắt)", 0.0, 80.0, 0.0, 2.0)
            min_ball_px = st.slider("Bỏ box nhỏ hơn (px, 0 = tắt)", 0.0, 20.0, 0.0, 1.0)

        run = st.button("▶ Phân tích", type="primary", use_container_width=True)

    if run:
        try:
            if mode == "Tải từ YouTube":
                with st.spinner("Đang tải video từ YouTube..."):
                    video_path = str(download_youtube(url, DATA))
            elif mode == "Tải file lên" and upload is not None:
                tmp = Path(tempfile.gettempdir()) / upload.name
                tmp.write_bytes(upload.getbuffer())
                video_path = str(tmp)
            if not video_path or not Path(video_path).exists():
                st.error("Chưa có video. Kiểm tra đường dẫn hoặc tải file lên.")
                st.stop()

            bar = st.progress(0.0, text="Đang detect...")
            model = load_model(model_path)
            res = process(video_path, model_path, str(DATA / "out"), sample_fps=fps,
                          imgsz=imgsz, conf=conf, lost_secs=lost, static_secs=static,
                          min_cut_s=min_cut, pad_s=pad, max_seconds=max_min * 60,
                          max_ball_px=max_ball_px, min_ball_px=min_ball_px,
                          model=model, stills=3,
                          progress=lambda f, m: bar.progress(min(1.0, f), text=m))
            bar.progress(1.0, text="Đang cắt video...")
            trimmed = DATA / "out" / "trimmed.mp4"
            cut_info = cut(video_path, res["segments"], str(trimmed))
            st.session_state["result"] = {**res, "cut": cut_info, "video": video_path}
        except Exception as exc:  # noqa: BLE001
            st.error(f"Lỗi: {exc}")

    payload = st.session_state.get("result")
    if not payload and st.query_params.get("demo"):
        payload = load_saved_demo()
        if payload:
            st.caption("Đang xem lại kết quả đã lưu trong `docs/demo/` (không chạy lại model).")
    if not payload:
        st.info("Chọn video ở sidebar rồi bấm **Phân tích**. Lần đầu nên để 3 phút để thử nhanh.")
        if DEFAULT_VIDEO.exists():
            st.video(str(DEFAULT_VIDEO))
        return

    s = payload["summary"]
    c = payload["cut"]
    a, b, d, e = st.columns(4)
    a.metric("Bóng trong khung", f"{s['detected_frac'] * 100:.0f}%")
    b.metric("Cắt bớt", f"{s['cut_pct']:.0f}%", f"-{s['cut_seconds']:.0f}s")
    d.metric("Số đoạn cắt", s["n_cuts"])
    e.metric("Thời gian xử lý", f"{s['runtime_s']:.0f}s CPU", f"{s['n_samples']} frame")

    st.subheader("Timeline trong / ngoài cuộc")
    tl = pd.read_csv(payload["timeline"])
    tl["out"] = (tl["state"] == "out").astype(int)
    tl["phút"] = tl["time_s"] / 60
    bucket = tl.groupby(tl["phút"].round(1))["out"].mean()
    st.area_chart(bucket.rename("tỉ lệ ngoài cuộc (1 = cắt)"), height=180,
                  color="#d94b3c")
    st.caption("Trục ngang: phút. Vùng cao = đoạn bị cắt. "
               f"Camera motion trung bình {s['camera_motion_mean']}.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Video đã cắt")
        if Path(payload["cut"]["out"]).exists():
            st.video(payload["cut"]["out"])
        st.download_button("Tải video đã cắt", Path(c["out"]).read_bytes(),
                           file_name="trimmed.mp4", mime="video/mp4")
    with right:
        st.subheader("Các đoạn bị cắt")
        cuts = json.loads(Path(payload["segments"]).read_text(encoding="utf-8"))["cuts"]
        if cuts:
            st.dataframe(pd.DataFrame(cuts, columns=["từ (s)", "đến (s)"])
                         .assign(**{"dài (s)": lambda x: (x["đến (s)"] - x["từ (s)"]).round(1)}),
                         use_container_width=True, hide_index=True)
        else:
            st.success("Không tìm thấy đoạn bóng ngoài cuộc nào đủ dài.")
        st.download_button("Tải segments.json", Path(payload["segments"]).read_bytes(),
                           file_name="segments.json", mime="application/json")

    stills = sorted(Path(payload["stills"]).glob("*.jpg")) if payload.get("stills") else []
    if stills:
        st.subheader("Frame minh hoạ")
        st.image([str(p) for p in stills], width=320)


if __name__ == "__main__":
    main()
