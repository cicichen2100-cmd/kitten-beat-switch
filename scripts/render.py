"""Cut between one 5.0F kitten edit and its source photograph."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from array import array
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter, ImageOps


SIZE = (720, 1280)
FPS, FRAMES = 30, 188
LENGTH = FRAMES / FPS
CUTS = (41, 81, 119)
TRACK = Path(__file__).resolve().parents[1] / "assets" / "pounce.m4a"


def encoder():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise ValueError("需要安装 FFmpeg 或 imageio-ffmpeg。") from exc


def run(exe, *args):
    p = subprocess.run([exe, "-hide_banner", "-nostdin", "-v", "error", *args],
                       capture_output=True, timeout=120)
    if p.returncode:
        raise ValueError(p.stderr.decode("utf-8", "replace").strip()[-1000:] or "FFmpeg 处理失败。")
    return p.stdout


def read_photo(path):
    with Image.open(path) as im:
        if getattr(im, "is_animated", False):
            raise ValueError("请使用静态原照和单张小猫图。")
        return ImageOps.exif_transpose(im).convert("RGB")


def plates(source, kitten, folder):
    photo, cat = read_photo(source), read_photo(kitten)
    ratio = (cat.width * photo.height) / (cat.height * photo.width)
    if abs(ratio - 1) > 0.015:
        raise ValueError("两图宽高比不一致，请让 5.0F 保持图1原画幅重新编辑。")
    scale = min(SIZE[0] / photo.width, SIZE[1] / photo.height)
    size = tuple(max(1, round(d * scale)) for d in photo.size)
    xy = tuple((d - s) // 2 for d, s in zip(SIZE, size))
    photo, cat = (im.resize(size, Image.Resampling.LANCZOS) for im in (photo, cat))
    if not ImageChops.difference(photo, cat).getbbox():
        raise ValueError("小猫图和原照相同，请检查生图任务的返回文件。")
    # Freeze the subtle edge glow so the margins never pulse during cuts.
    base = Image.new("RGB", SIZE)
    base.paste(photo, xy)
    if size != SIZE:
        base = base.filter(ImageFilter.GaussianBlur(40)).point(lambda c: c * 0.15)
    for label, im in (("source", photo), ("kitten", cat)):
        base.paste(im, xy)
        base.save(folder / (label + ".png"), compress_level=1)


def mono(exe, track):
    # Honour delayed audio in video files, decoding only the part used here.
    raw = run(exe, "-i", track, "-map", "0:a:0", "-af", "aresample=12000:first_pts=0",
              "-t", str(LENGTH), "-ac", "1", "-f", "s16le", "-")
    samples = array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if len(samples) < round(12000 * (LENGTH - 0.1)):
        raise ValueError("配乐太短，请提供约 6.27 秒或更长的音频。")
    if max(map(abs, samples)) < 12:
        raise ValueError("配乐没有可用的声音。")
    return samples


def snap(samples):
    """Find nearby attacks in 10 ms windows using energy and first differences."""
    levels = []
    for offset in range(0, len(samples) - 119, 120):
        x = samples[offset:offset + 120]
        low = math.sqrt(sum(v * v for v in x))
        high = math.sqrt(sum((a - b) ** 2 for a, b in zip(x, x[1:])))
        levels.append(low + 1.8 * high)
    onsets = [0.] * len(levels)
    for i in range(5, len(levels) - 1):
        baseline = sum(levels[i - 5:i]) / 5
        attack = 0.75 * levels[i] + 0.25 * levels[i + 1]
        onsets[i] = max(0., attack - max(1.25 * baseline, levels[i - 1]))
    result = []
    for frame in CUTS:
        center = round(100 * frame / FPS)
        best = max(range(center - 23, center + 24),
                   key=lambda j: onsets[j] / (1 + ((j - center) / 17) ** 2))
        result.append(round(best * FPS / 100) if onsets[best] > max(levels) * 0.035 else frame)
    return tuple(result)


def render(args):
    exe = encoder()
    target = args.out.resolve()
    track = None if args.silent else (args.audio or TRACK).resolve()
    if target.suffix.lower() != ".mp4" or target in (args.source, args.kitten, track):
        raise ValueError("请指定独立的 MP4 输出路径。")
    cuts = CUTS
    if args.audio:
        pcm = mono(exe, track)
        if not args.fixed:
            cuts = snap(pcm)
    a, b, c = cuts
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)
        plates(args.source, args.kitten, folder)
        video = folder / "render.mp4"
        # Decode each PNG once. Overlay uses zero-based frame numbers.
        hold = f"loop=loop={FRAMES - 1}:size=1:start=0,setpts=N"
        layers = (f"[0:v]{hold}[orig];[1:v]{hold}[cat];"
                  f"[orig][cat]overlay=enable='lt(n,{a})+between(n,{b},{c - 1})'[v]")
        sound = []
        if args.audio:
            sound = ["-map", "2:a:0", "-af",
                     "aresample=48000:first_pts=0,apad=pad_len=4800,afade=t=out:st=6.21:d=0.055",
                     "-c:a", "aac", "-b:a", "192k"]
        elif track:
            sound = ["-map", "2:a:0", "-c:a", "copy"]
        run(exe, "-framerate", str(FPS), "-i", folder / "source.png",
            "-framerate", str(FPS), "-i", folder / "kitten.png",
            *(["-i", track] if track else []), "-filter_complex", layers,
            "-map", "[v]", *sound, "-map_metadata", "-1", "-t", str(LENGTH),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "15",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", video)
        frames = run(exe, "-i", video, "-map", "0:v:0", "-vf", "scale=18:32",
                     "-vsync", "0", "-pix_fmt", "gray", "-f", "rawvideo", "-")
        if len(frames) != FRAMES * 18 * 32:
            raise ValueError("视频帧数异常，未交付成片。")
        if track:
            mono(exe, video)
        os.replace(video, target)
    return {"status": "success", "publish_file_paths": [str(target)], "fps": FPS,
            "frames": FRAMES, "cuts": cuts, "audio": bool(track)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="图1原照")
    parser.add_argument("--kitten", required=True, type=Path, help="5.0F 返回的同构图小猫图")
    parser.add_argument("--out", type=Path, default=Path("outputs/final.mp4"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audio", type=Path, help="指定本地音频或含声视频")
    group.add_argument("--silent", action="store_true", help="导出静音版")
    parser.add_argument("--fixed", action="store_true", help="换音乐时仍保留原始帧位")
    args = parser.parse_args()
    args.source, args.kitten = args.source.resolve(), args.kitten.resolve()
    if args.audio:
        args.audio = args.audio.resolve(strict=False)
    try:
        print(json.dumps(render(args), ensure_ascii=False))
    except (ValueError, OSError, subprocess.SubprocessError, Image.DecompressionBombError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
