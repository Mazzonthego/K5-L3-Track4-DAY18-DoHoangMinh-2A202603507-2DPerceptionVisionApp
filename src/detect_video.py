#!/usr/bin/env python3
"""Detect bong tren video + quyet dinh doan bong ngoai cuoc.

Ba tin hieu duoc dung (co the tat bang nguong lon):

1. Mat bong lien tuc  >= --lost-secs   (bong ra khoi khung hinh / bi che khuat lau)
2. Bong dung yen       >= --static-secs (toc do < --static-speed px/s)
3. Bong ra ngoai polygon san >= --outside-secs (chi bat khi truyen --polygon)

Doan bi cat phu TOAN BO khoang chet (tu luc bong vua bi thay lan cuoi den khi bong quay lai),
khong phai chi phan du vuot nguong.

Pipeline 2 pass:
  Pass 1 - chay YOLO + tracker, ghi lai detection tho cho tung mau.
  Pass 2 - xac nhan hien dien (debounce) roi dem cac tin hieu tren timeline da lam sach.
           Mot detection don le (khong co can ke) duoc coi la nhieu -> khong lam reset
           bo dem "mat bong", tranh cat nham o giua khoang bong that.

Ket qua: detections.csv, timeline.csv, segments.json (cuts/keep) va vai anh
annotate de lam docs/errors.

    python src/detect_video.py --video data/raw_match.mp4 --model models/best.pt \
        --out data/out --fps 2 --imgsz 960 --conf 0.10 --max-seconds 300
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BATCH = 8


def _inside(poly: np.ndarray | None, x: float, y: float) -> bool:
    if poly is None:
        return True
    return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def load_polygon(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"WARN khong thay polygon {path}, bo qua kiem tra vi tri", file=sys.stderr)
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    pts = data.get("polygon", data.get("points", data)) if isinstance(data, dict) else data
    return np.array([[float(x), float(y)] for x, y in pts], dtype=np.float32)


def _camera_shift(prev_gray: np.ndarray | None, gray: np.ndarray,
                  width: int, height: int) -> tuple[float, float]:
    """Uoc luong dich chuyen toan canh (camera pan/tilt) bang optical flow trung vi.

    Video duoc quay bang dien thoai tren tripod nhung nguoi van tay pan theo bong,
    nen "bong dung yen" phai tinh tren he toa do dung camera. Flow trung vi bo qua
    vong chuyen dong cua bong va cac cau thu.
    """
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 0.0, 0.0
    try:
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 15, 2, 5, 1.2, 0)
    except cv2.error:
        return 0.0, 0.0
    vx = float(np.median(flow[..., 0]))
    vy = float(np.median(flow[..., 1]))
    sx = width / gray.shape[1]
    sy = height / gray.shape[0]
    return vx * sx, vy * sy


def _merge(runs: list[list[float]], gap: float) -> list[list[float]]:
    out: list[list[float]] = []
    for s, e in sorted(runs):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _complement(cuts: list[list[float]], t0: float, t1: float) -> list[list[float]]:
    keep, cursor = [], t0
    for s, e in cuts:
        if s > cursor:
            keep.append([round(cursor, 2), round(s, 2)])
        cursor = max(cursor, e)
    if cursor < t1:
        keep.append([round(cursor, 2), round(t1, 2)])
    return [k for k in keep if k[1] - k[0] > 0.5]


def process(video: str, model_path: str, out_dir: str, sample_fps: float = 2.0,
            imgsz: int = 640, conf: float = 0.25, lost_secs: float = 8.0,
            static_secs: float = 10.0, static_speed: float = 2.0,
            outside_secs: float = 1.5, gate_px: float = 320.0,
            min_cut_s: float = 10.0, merge_gap_s: float = 3.0, pad_s: float = 2.0,
            max_cut_pct: float = 0.6, start_s: float = 0.0, max_seconds: float = 0.0,
            polygon_path: str | None = None, stills: int = 4,
            max_ball_px: float = 0.0, min_ball_px: float = 0.0, confirm: int = 2,
            model: YOLO | None = None, progress=None) -> dict:
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"khong mo duoc video {video}")
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n_frames / native_fps if n_frames else 0.0
    t0 = max(0.0, start_s)
    t1 = duration if max_seconds <= 0 else min(duration, t0 + max_seconds)
    stride = max(1, int(round(native_fps / max(sample_fps, 0.1))))
    fps_eff = native_fps / stride
    dt = 1.0 / fps_eff

    poly = load_polygon(polygon_path)
    if model is None:
        model = YOLO(model_path)

    still_times = list(np.linspace(t0 + 1.0, t1 - 1.0, stills)) if stills else []
    still_dir = out / "stills"
    if still_times:
        still_dir.mkdir(exist_ok=True)

    # ---------------- PASS 1: YOLO + tracker -> raw detection per sample ----------
    # tracker state (dung cho chon box lien hop)
    st = {"x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "t": 0.0, "seen": -1e9, "have": False,
          "cam_x": 0.0, "cam_y": 0.0}
    trail: list[tuple[float, float]] = []

    records: list[dict] = []          # raw detection theo thu tu thoi gian
    still_shots: list[tuple[int, np.ndarray]] = []
    prev_gray = None
    cam_acc_x = 0.0
    cam_acc_y = 0.0
    motion_vals: list[float] = []
    cam_shift_vals: list[float] = []
    n_det = 0
    n_samples = 0
    still_idx = 0

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * native_fps))
    idx = int(t0 * native_fps)
    f_end = int(t1 * native_fps)
    frames: list[np.ndarray] = []
    times: list[float] = []

    def handle_batch(frames: list[np.ndarray], times: list[float], prev_gray):
        nonlocal st, trail, cam_acc_x, cam_acc_y, n_det, n_samples
        results = model.predict(frames, imgsz=imgsz, conf=conf, verbose=False, device="cpu")
        for frame, t, res in zip(frames, times, results):
            n_samples += 1
            gray = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY)
            cam_dx, cam_dy = _camera_shift(prev_gray, gray, frame.shape[1], frame.shape[0])
            cam_acc_x += cam_dx
            cam_acc_y += cam_dy
            cands = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for box, c in zip(xyxy, confs):
                    # Bo qua box qua lon (dau/giay cau thu, vat the tinh) hoac qua nho (nhieu).
                    side = max(float(box[2] - box[0]), float(box[3] - box[1]))
                    if max_ball_px > 0 and side > max_ball_px:
                        continue
                    if min_ball_px > 0 and side < min_ball_px:
                        continue
                    cands.append((float(c), box))
            # chon ung vien gan vi tri du doan nhat (tranh bong phu nam san)
            chosen = None
            if cands:
                if st["have"] and (t - st["t"]) < 1.5:
                    px = st["x"] + st["vx"] * (t - st["t"])
                    py = st["y"] + st["vy"] * (t - st["t"])
                    cands.sort(key=lambda c: math.hypot((c[1][0] + c[1][2]) / 2 - px,
                                                        (c[1][1] + c[1][3]) / 2 - py))
                    if math.hypot((cands[0][1][0] + cands[0][1][2]) / 2 - px,
                                  (cands[0][1][1] + cands[0][1][3]) / 2 - py) <= gate_px:
                        chosen = cands[0]
                    elif t - st["seen"] > 3.0:
                        chosen = max(cands, key=lambda c: c[0])
                else:
                    chosen = max(cands, key=lambda c: c[0])

            rec = {"t": round(t, 2), "raw": chosen is not None, "cx": 0.0, "cy": 0.0,
                   "w": 0.0, "h": 0.0, "c": 0.0, "cam_dx": round(cam_dx, 2),
                   "cam_dy": round(cam_dy, 2), "motion": 0.0}
            if chosen is not None:
                _, box = chosen
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                c = chosen[0]
                if st["have"] and (t - st["t"]) > 1e-6:
                    # buoc dich camera giua hai lan phat hien (camera pan theo bong)
                    dx_cam = cam_acc_x - st.get("cam_x", 0.0)
                    dy_cam = cam_acc_y - st.get("cam_y", 0.0)
                    nvx = ((cx - st["x"]) - dx_cam) / (t - st["t"])
                    nvy = ((cy - st["y"]) - dy_cam) / (t - st["t"])
                    st["vx"] = 0.6 * st["vx"] + 0.4 * nvx
                    st["vy"] = 0.6 * st["vy"] + 0.4 * nvy
                st.update(x=cx, y=cy, t=t, seen=t, have=True,
                          cam_x=cam_acc_x, cam_y=cam_acc_y)
                n_det += 1
                trail.append((cx, cy))
                trail = trail[-40:]
                rec.update(cx=round(cx, 1), cy=round(cy, 1),
                           w=round(box[2] - box[0], 1), h=round(box[3] - box[1], 1),
                           c=round(c, 3))
            motion = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0 if prev_gray is not None else 0.0
            rec["motion"] = round(motion, 4)
            motion_vals.append(motion)
            cam_shift_vals.append(math.hypot(cam_dx, cam_dy))
            records.append(rec)

            if still_times and t >= still_times[0]:
                still_times.pop(0)
                still_shots.append((len(records) - 1, frame.copy()))
            prev_gray = gray
        return prev_gray

    try:
        while idx < f_end:
            if not cap.grab():
                break
            if idx % stride == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    frames.append(frame)
                    times.append(idx / native_fps)
                    if len(frames) >= BATCH:
                        prev_gray = handle_batch(frames, times, prev_gray)
                        frames, times = [], []
                        if progress:
                            progress(min(1.0, (idx - int(t0 * native_fps)) /
                                         max(1, f_end - int(t0 * native_fps))),
                                     f"detect {idx}/{f_end} frame")
            idx += 1
        if frames:
            handle_batch(frames, times, prev_gray)
    finally:
        cap.release()

    # ---------------- PASS 2: xac nhan hien dien + dem tin hieu -----------------
    n = len(records)
    confirmed = [False] * n
    for i, rec in enumerate(records):
        if not rec["raw"]:
            continue
        if confirm <= 1:
            confirmed[i] = True
            continue
        left = records[i - 1]["raw"] if i > 0 else False
        right = records[i + 1]["raw"] if i + 1 < n else False
        confirmed[i] = left or right

    det_rows, time_rows = [], []
    cuts_runs: list[list[float]] = []
    cur_run: list[float] | None = None
    trail2: list[tuple[float, float]] = []

    last_t = None
    last_x = last_y = 0.0
    last_cam_x = last_cam_y = 0.0
    vx = vy = 0.0
    have_track = False
    cam_x = cam_y = 0.0
    static_acc = 0.0
    static_start = None
    outside_acc = 0.0
    outside_start = None
    seen_t = -1e9
    still_map = dict(still_shots)
    still_written = 0

    for i, rec in enumerate(records):
        t = rec["t"]
        cam_x += rec["cam_dx"]
        cam_y += rec["cam_dy"]
        ok = confirmed[i]
        speed = 0.0
        outside = False
        cx = cy = 0.0
        if ok:
            cx, cy = rec["cx"], rec["cy"]
            if have_track and (t - last_t) > 1e-6:
                dx_cam = cam_x - last_cam_x
                dy_cam = cam_y - last_cam_y
                nvx = ((cx - last_x) - dx_cam) / (t - last_t)
                nvy = ((cy - last_y) - dy_cam) / (t - last_t)
                vx = 0.6 * vx + 0.4 * nvx
                vy = 0.6 * vy + 0.4 * nvy
            last_t, last_x, last_y = t, cx, cy
            last_cam_x, last_cam_y = cam_x, cam_y
            have_track = True
            seen_t = t
            speed = math.hypot(vx, vy)
            outside = not _inside(poly, cx, cy)
            trail2.append((cx, cy))
            trail2 = trail2[-40:]
            det_rows.append([rec["t"], rec["cx"], rec["cy"], rec["w"], rec["h"], rec["c"], 1])
        elif rec["raw"]:
            # raw co nhung khong duoc xac nhan -> ghi de theo doi, khong phai "co bong"
            det_rows.append([rec["t"], rec["cx"], rec["cy"], rec["w"], rec["h"], rec["c"], 0])

        missing = t - seen_t if have_track else 0.0
        inside_now = ok and not outside
        if ok and speed < static_speed:
            if static_acc <= 0:
                static_start = t
            static_acc += dt
        else:
            static_acc = 0.0
            static_start = None
        if ok and outside:
            if outside_acc <= 0:
                outside_start = t
            outside_acc += dt
        else:
            outside_acc = 0.0
            outside_start = None

        # Doan cat phu TOAN BO khoang chet: vi tri bat dau la luc bong vua bi
        # phat hien lan cuoi (mat bong) hoac luc bong bat dau dung yen,
        # khong phai moc "da du dieu kien" (nguoc lai se bo sot phan lon).
        triggers: list[float] = []
        if missing >= lost_secs:
            triggers.append(seen_t)
        if static_acc >= static_secs and static_start is not None:
            triggers.append(static_start)
        if outside_acc >= outside_secs and outside_start is not None:
            triggers.append(outside_start)
        out_flag = bool(triggers)
        cut_start = min(triggers) if triggers else t

        if out_flag:
            if cur_run is not None and t - cur_run[1] <= merge_gap_s + dt:
                cur_run[1] = t + dt
                cur_run[0] = min(cur_run[0], cut_start)
            else:
                cur_run = [cut_start, t + dt]
                cuts_runs.append(cur_run)
        else:
            cur_run = None

        time_rows.append([rec["t"], int(ok), int(inside_now), int(outside),
                          round(speed, 2), round(missing, 2), round(static_acc, 2),
                          rec["motion"], rec["cam_dx"], rec["cam_dy"],
                          "out" if out_flag else ("in" if ok else "unknown")])

        if i in still_map:
            ann = still_map[i].copy()
            if poly is not None:
                cv2.polylines(ann, [poly.astype(np.int32)], True, (255, 200, 0), 2)
            for k in range(1, len(trail2)):
                cv2.line(ann, tuple(int(v) for v in trail2[k - 1]),
                         tuple(int(v) for v in trail2[k]), (0, 200, 255), 2)
            if ok:
                cv2.rectangle(ann, (int(cx - rec["w"] / 2), int(cy - rec["h"] / 2)),
                              (int(cx + rec["w"] / 2), int(cy + rec["h"] / 2)), (0, 255, 0), 2)
                cv2.circle(ann, (int(cx), int(cy)), 14, (0, 255, 0), 2)
            label = "OUT" if out_flag else ("IN" if ok else "NO BALL")
            color = (0, 0, 255) if out_flag else ((0, 200, 0) if ok else (0, 165, 255))
            cv2.putText(ann, f"{label}  t={t:0.0f}s", (12, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3, cv2.LINE_AA)
            cv2.imwrite(str(still_dir / f"still_{still_written:02d}.jpg"), ann,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            still_written += 1

    # ---- segments ----
    runs = [[s, e] for s, e in cuts_runs if e - s >= min_cut_s]
    runs = _merge(runs, merge_gap_s)
    runs = [[max(t0, s - pad_s), min(t1, e + pad_s)] for s, e in runs]
    runs = _merge(runs, 0.0)
    total_cut = sum(e - s for s, e in runs)
    allow = max_cut_pct * (t1 - t0)
    capped = False
    if total_cut > allow > 0:
        capped = True
        kept, acc = [], 0.0
        for s, e in sorted(runs, key=lambda r: r[1] - r[0], reverse=True):
            if acc + (e - s) <= allow:
                kept.append([s, e])
                acc += e - s
        runs = _merge(kept, 0.0)
        total_cut = sum(e - s for s, e in runs)

    keep = _complement(runs, t0, t1)
    summary = {
        "video": str(video),
        "duration_s": round(duration, 2),
        "analyzed_s": [round(t0, 2), round(t1, 2)],
        "n_samples": n_samples,
        "detected_frac": round(sum(1 for r in confirmed if r) / n_samples, 3) if n_samples else 0.0,
        "raw_detected_frac": round(n_det / n_samples, 3) if n_samples else 0.0,
        "cut_seconds": round(total_cut, 1),
        "cut_pct": round(100 * total_cut / max(1e-6, t1 - t0), 1),
        "keep_seconds": round(sum(e - s for s, e in keep), 1),
        "n_cuts": len(runs),
        "camera_motion_mean": round(float(np.mean(motion_vals)) if motion_vals else 0.0, 4),
        "camera_shift_px_mean": round(float(np.mean(cam_shift_vals)) if cam_shift_vals else 0.0, 2),
        "camera_shift_px_max": round(float(np.max(cam_shift_vals)) if cam_shift_vals else 0.0, 2),
        "capped_by_max_cut_pct": capped,
        "params": {"sample_fps": fps_eff, "imgsz": imgsz, "conf": conf, "lost_secs": lost_secs,
                   "static_secs": static_secs, "min_cut_s": min_cut_s, "pad_s": pad_s,
                   "max_ball_px": max_ball_px, "min_ball_px": min_ball_px,
                   "confirm": confirm},
        "runtime_s": round(time.time() - t_start, 1),
        "device": "cpu",
        "video_size": [width, height],
    }
    (out / "segments.json").write_text(json.dumps(
        {"cuts": [[round(s, 2), round(e, 2)] for s, e in runs],
         "keep": [[round(s, 2), round(e, 2)] for s, e in keep],
         "summary": summary}, indent=2), encoding="utf-8")

    with (out / "detections.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["time_s", "cx", "cy", "w_px", "h_px", "conf", "confirmed"])
        wr.writerows(det_rows)
    with (out / "timeline.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["time_s", "detected", "inside_pitch", "outside_pitch", "speed_px_s",
                     "missing_s", "static_s", "camera_motion", "cam_dx_px", "cam_dy_px", "state"])
        wr.writerows(time_rows)

    return {"out_dir": str(out), "segments": str(out / "segments.json"),
            "detections": str(out / "detections.csv"), "timeline": str(out / "timeline.csv"),
            "stills": str(still_dir) if stills else None, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--lost-secs", type=float, default=8.0)
    ap.add_argument("--static-secs", type=float, default=10.0)
    ap.add_argument("--static-speed", type=float, default=2.0)
    ap.add_argument("--outside-secs", type=float, default=1.5)
    ap.add_argument("--min-cut", type=float, default=10.0)
    ap.add_argument("--pad", type=float, default=2.0)
    ap.add_argument("--max-cut-pct", type=float, default=0.6)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--polygon", default="")
    ap.add_argument("--stills", type=int, default=4)
    ap.add_argument("--max-ball-px", type=float, default=0.0,
                    help="bo qua box rong/to hon nguong (0 = tat)")
    ap.add_argument("--min-ball-px", type=float, default=0.0,
                    help="bo qua box nho hon nguong (0 = tat)")
    ap.add_argument("--confirm", type=int, default=2,
                    help="so mau lien tiep can co de xac nhan co bong (1 = tat debounce)")
    args = ap.parse_args()

    res = process(args.video, args.model, args.out, sample_fps=args.fps, imgsz=args.imgsz,
                  conf=args.conf, lost_secs=args.lost_secs, static_secs=args.static_secs,
                  static_speed=args.static_speed, outside_secs=args.outside_secs,
                  min_cut_s=args.min_cut, pad_s=args.pad, max_cut_pct=args.max_cut_pct,
                  start_s=args.start, max_seconds=args.max_seconds,
                  polygon_path=args.polygon or None, stills=args.stills,
                  max_ball_px=args.max_ball_px, min_ball_px=args.min_ball_px,
                  confirm=args.confirm,
                  progress=lambda f, m: print(f"  {m} ({f * 100:.0f}%)"))
    s = res["summary"]
    print(f"OK {s['n_samples']} mau, bong thay {s['detected_frac'] * 100:.1f}% "
          f"(raw {s['raw_detected_frac'] * 100:.1f}%), "
          f"cat {s['n_cuts']} doan = {s['cut_seconds']}s ({s['cut_pct']}%), "
          f"giu {s['keep_seconds']}s, {s['runtime_s']}s CPU")
    print(f"   segments: {res['segments']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
