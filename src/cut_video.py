#!/usr/bin/env python3
"""Cat video theo segments.json (giu lai cac doan `keep`).

Dung ffmpeg re-encode (libx264) de cat chinh xac tung frame; giu audio neu co.

    python src/cut_video.py --video data/raw_match.mp4 \
        --segments data/out/segments.json --out data/out/trimmed.mp4
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def has_audio(video: str) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    res = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a",
                          "-show_entries", "stream=index", "-of", "csv=p=0", video],
                         capture_output=True, text=True)
    return bool(res.stdout.strip())


def build_cmd(video: str, keeps: list[list[float]], out: str, audio: bool,
              crf: int, scale: int, preset: str) -> list[str]:
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", video]
    parts, chains = [], []
    for i, (s, e) in enumerate(keeps):
        parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS,"
                     f"scale={scale}:-2:flags=bicubic[v{i}]")
        if audio:
            parts.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{i}]")
    if audio:
        pairs = "".join(f"[v{i}][a{i}]" for i in range(len(keeps)))
        parts.append(f"{pairs}concat=n={len(keeps)}:v=1:a=1[v][a]")
    else:
        pairs = "".join(f"[v{i}]" for i in range(len(keeps)))
        parts.append(f"{pairs}concat=n={len(keeps)}:v=1:a=0[v]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[v]"]
    if audio:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "128k"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", out]
    return cmd


def cut(video: str, segments_json: str, out_mp4: str, max_seconds: float = 0.0,
        crf: int = 23, scale: int = 1280, preset: str = "veryfast") -> dict:
    data = json.loads(Path(segments_json).read_text(encoding="utf-8"))
    keeps = [[float(s), float(e)] for s, e in data.get("keep", [])]
    if not keeps:
        raise RuntimeError("segments.json khong co doan nao de giu")
    if max_seconds > 0:
        clipped, acc = [], 0.0
        for s, e in keeps:
            if acc >= max_seconds:
                break
            e = min(e, s + (max_seconds - acc))
            if e - s > 0.2:
                clipped.append([s, e])
                acc += e - s
        keeps = clipped
    audio = has_audio(video)
    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(video, keeps, out_mp4, audio, crf, scale, preset)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg loi: {res.stderr[-1200:]}")
    return {"out": out_mp4, "n_segments": len(keeps),
            "seconds": round(sum(e - s for s, e in keeps), 1),
            "audio": audio, "size_mb": round(Path(out_mp4).stat().st_size / 1048576, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--scale", type=int, default=1280)
    args = ap.parse_args()
    r = cut(args.video, args.segments, args.out, args.max_seconds, args.crf, args.scale)
    print(f"OK cat {r['n_segments']} doan = {r['seconds']}s, audio={r['audio']}, "
          f"{r['size_mb']} MB -> {r['out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
