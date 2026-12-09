#!/usr/bin/env python3
"""Overlay continuous-inference trajectories on the corresponding camera video."""

import argparse
import json
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from run_continuous_inference import LocalChunk, ReplayCamera
from safetensors.numpy import load_file


def project_trajectory(xyz, camera, ego_to_camera):
    points = ego_to_camera.apply(xyz)
    in_front = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-6)
    on_axis = in_front & np.all(points[:, :2] == 0, axis=1)
    pixels = np.full((len(points), 2), np.nan)
    off_axis = in_front & ~on_axis
    if off_axis.any():
        pixels[off_axis] = camera.ray2pixel(points[off_axis])
    pixels[on_axis] = camera.principal_point
    visible = np.isfinite(pixels).all(axis=1) & ~camera.is_out_of_bounds(pixels)
    return pixels, visible


def first_candidate_text(text):
    while isinstance(text, list) and text:
        text = text[0]
    return text if isinstance(text, str) else ""


def overlay_font(height):
    size = max(14, round(height * 0.027))
    for directory in ("/usr/share/fonts/noto-cjk", "/usr/share/fonts/opentype/noto"):
        path = Path(directory) / "NotoSansCJK-Regular.ttc"
        if path.is_file():
            return ImageFont.truetype(str(path), size=size, index=2)
    return ImageFont.load_default(size=size)


def wrap_lines(text, font, width, max_lines):
    remaining = " ".join(text.split())
    lines = []
    while remaining and len(lines) < max_lines:
        length = (
            bisect_right(
                range(len(remaining) + 1), width, key=lambda end: font.getlength(remaining[:end])
            )
            - 1
        )
        if length < len(remaining):
            last_space = remaining.rfind(" ", 0, length + 1)
            if last_space > 0:
                length = last_space
        length = max(1, length)
        lines.append(remaining[:length].rstrip())
        remaining = remaining[length:].lstrip()
    if remaining:
        last = lines[-1]
        while last and font.getlength(last + "…") > width:
            last = last[:-1].rstrip()
        lines[-1] = last + "…"
    return lines


def draw_text_panel(image, header, frame, font):
    vqa = frame.get("vqa") or {}
    entries = [("Navigation", frame.get("nav_text") or "No instruction recorded", 2)]
    reasoning = first_candidate_text(frame.get("cot"))
    if reasoning:
        entries.append(("Driving CoC", reasoning, 3))
    if vqa.get("question"):
        entries.append(("VQA question", vqa["question"], 3))
    entries.append(("VQA answer", vqa.get("answer") or "No answer recorded", 6))

    margin = max(8, round(image.height * 0.02))
    gap = max(6, round(font.size * 0.45))
    line_height = round(font.size * 1.45)
    label_width = round(font.getlength("VQA question")) + gap * 2
    panel_width = min(round(image.width * 0.58), image.width - 2 * margin)
    text_width = panel_width - label_width - 2 * gap
    rows = [
        (label, wrap_lines(text, font, text_width, max_lines)) for label, text, max_lines in entries
    ]
    body_height = sum(len(lines) * line_height + gap for _, lines in rows)
    panel_height = 2 * gap + line_height + body_height
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rounded_rectangle(
        (margin, margin, margin + panel_width, margin + panel_height),
        radius=gap,
        fill=(15, 27, 32, 224),
    )
    left, y = margin + gap, margin + gap
    draw.text((left, y), header, font=font, fill="#66f0d5", anchor="lt")
    y += line_height + gap
    for label, lines in rows:
        draw.text((left, y), label, font=font, fill="#a6c6ca", anchor="lt")
        for line in lines:
            draw.text((left + label_width, y), line, font=font, fill="white", anchor="lt")
            y += line_height
        y += gap


def draw_overlay(image, timestamp_us, projection, frame, font):
    draw = ImageDraw.Draw(image)
    label = "No prediction"
    if projection is not None:
        pixels, visible = projection
        label = "Predicted trajectory" if visible.any() else "Trajectory outside view"
        indices = np.flatnonzero(visible)
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        for run in runs:
            if len(run) > 1:
                line = [tuple(pixel) for pixel in pixels[run]]
                draw.line(line, fill="#172020", width=12, joint="curve")
                draw.line(line, fill="#49f4d0", width=7, joint="curve")
        for x, y in pixels[visible]:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#49f4d0")

    draw_text_panel(image, f"{label}  |  {timestamp_us / 1e6:.2f} s", frame, font)


def render_clip(dataset, camera_name, clip_id, records, report_dir, output, fps):
    intrinsics = dataset.get_clip_feature(clip_id, "camera_intrinsics")
    extrinsics = dataset.get_clip_feature(clip_id, "sensor_extrinsics")
    camera = intrinsics.camera_models[camera_name]
    # Each prediction is in the ego frame of the selected camera capture time.
    ego_to_camera = extrinsics.sensor_poses[camera_name].inv()
    destination = output / f"{clip_id}.mp4"
    with (
        closing(dataset.get_clip_feature(clip_id, camera_name)) as reader,
        TemporaryDirectory(dir=output) as staging,
    ):
        temporary = Path(staging) / destination.name
        replay = ReplayCamera(reader)
        requested = np.array(
            sorted(t0_us for t0_us, frame in records.items() if frame["status"] == "ok"),
            dtype=np.int64,
        )
        reference = replay.timestamps
        indices = reference.searchsorted(requested)
        if np.any(indices >= len(reference)) or np.any(reference[indices] != requested):
            raise ValueError(f"Report times do not match {camera_name} capture times for {clip_id}")
        timestamps = reference[indices[0] : indices[-1] + 1]
        font = overlay_font(camera.height)
        visible_count = 0
        with (
            closing(replay.decoder),
            av.open(str(temporary), "w", options={"movflags": "+faststart"}) as video,
        ):
            stream = video.add_stream("libx264", rate=fps or reader.fps, options={"crf": "20"})
            stream.width, stream.height = camera.width, camera.height
            stream.pix_fmt = "yuv420p"
            for timestamp in timestamps:
                frames, _ = replay.decode_images_from_timestamps(np.array([timestamp]))
                image = Image.fromarray(frames[0])
                if image.size != (camera.width, camera.height):
                    raise ValueError(f"Camera frames do not match calibration for {clip_id}")
                projection = None
                record = records.get(timestamp, {})
                if record.get("status") == "ok":
                    prediction = report_dir / record["prediction"]
                    xyz = load_file(str(prediction))["pred_xyz"][0, 0, 0]
                    projection = project_trajectory(xyz, camera, ego_to_camera)
                    visible_count += int(projection[1].any())
                draw_overlay(image, timestamp, projection, record, font)
                for packet in stream.encode(av.VideoFrame.from_image(image)):
                    video.mux(packet)
            for packet in stream.encode():
                video.mux(packet)
        temporary.replace(destination)

    print(f"{destination}: {len(timestamps)} frames, {visible_count} with visible trajectories")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, required=True, help="Continuous-inference report.json"
    )
    parser.add_argument("--data-root", type=Path, help="Override the chunk directory in the report")
    parser.add_argument(
        "--output", type=Path, help="Video directory (default: videos beside the report)"
    )
    parser.add_argument("--clip-id", help="Render one clip (default: all clips with predictions)")
    parser.add_argument("--fps", type=Fraction, help="Playback FPS (default: source video rate)")
    parser.add_argument(
        "--vqa-results", type=Path, help="Optional VQA JSON keyed by clip and t0_us"
    )
    args = parser.parse_args(argv)
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps must be positive")

    report = json.loads(args.report.read_text(encoding="utf-8"))
    data_root = args.data_root or Path(report["data_root"])
    if not (data_root / "clip_index.parquet").is_file():
        parser.error(
            f"Missing clip_index.parquet in {data_root}. Pass the chunk directory to --data-root."
        )
    records = defaultdict(dict)
    for frame in report["frames"]:
        clip_id = frame["clip_id"]
        if args.clip_id in (None, clip_id):
            records[clip_id][frame["t0_us"]] = frame
    clips = {
        clip_id: frames
        for clip_id, frames in records.items()
        if any(frame["status"] == "ok" for frame in frames.values())
    }
    if not clips:
        parser.error("The report contains no successful predictions for the selected clips")

    if args.vqa_results is not None:
        sidecar = json.loads(args.vqa_results.read_text(encoding="utf-8"))
        matches = 0
        for entry in sidecar["frames"]:
            frame = clips.get(entry["clip_id"], {}).get(entry["t0_us"])
            if frame is not None:
                frame["vqa"] = {"question": entry["question"], "answer": entry["answer"]}
                matches += 1
        if not matches:
            parser.error(
                "The VQA file has no clip IDs and timestamps matching the selected reports"
            )

    dataset = LocalChunk(data_root)
    output = args.output or args.report.parent / "videos"
    output.mkdir(parents=True, exist_ok=True)
    for clip_id, frames in clips.items():
        render_clip(
            dataset,
            report["reference_camera"],
            clip_id,
            frames,
            args.report.parent,
            output,
            args.fps,
        )


if __name__ == "__main__":
    main()
