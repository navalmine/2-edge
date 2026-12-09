#!/usr/bin/env python3
"""Replay a local PhysicalAI-AV chunk at every front-wide camera timestamp."""

import argparse
import json
import os
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from physical_ai_av import PhysicalAIAVDatasetInterface
from physical_ai_av.dataset import Features
from safetensors.torch import save_file

from alpamayo2_edge.checkpoint import load_model
from alpamayo2_edge.helper import get_processor, prepare_model_inputs, to_device
from alpamayo2_edge.inference import _json_value, predict, validate_predictions
from alpamayo2_edge.load_physical_aiavdataset import (
    _CAMERAS,
    _DRIVING_CAMERA_OFFSETS_US,
    _DRIVING_HISTORY_OFFSETS_US,
    _MIN_DRIVING_T0_US,
    load_physical_aiavdataset,
)

REPO = Path(__file__).resolve().parents[1]
LAB_DATA_ROOT = Path("/data_6/ph/data/physicalai")
LOCAL_DATA_ROOT = REPO.parent / ".data/physicalai"
DEFAULT_CHUNK = 341
REFERENCE_CAMERA = "camera_front_wide_120fov"
TIMING_STAGES = {
    "load": "Read and align six camera streams and ego history for the current frame",
    "encode": "Input preparation, host-to-device transfer, ego tokens and vision encoder",
    "prefill": "Build the prompt KV cache, excluding the vision encoder",
    "decode": "Generate reasoning tokens and finalize the KV cache for the action expert",
    "action": "Prepare the expert inputs, sample actions and convert them to a trajectory",
    "postprocess": "Decode generated text, validate and copy predictions to the host",
    "total": "Wall time from input loading through postprocessing, before writing predictions",
}


class LocalChunk(PhysicalAIAVDatasetInterface):
    """Use the SDK's feature readers with local files and no Hub requests."""

    def __init__(self, root):
        self.root = root
        plan = root / "plan.json"
        self.plan = json.loads(plan.read_text()) if plan.is_file() else {}
        self.revision = self.plan.get("revision")
        features = pd.read_csv(root / "features.csv", index_col="feature")
        features["clip_files_in_zip"] = features["clip_files_in_zip"].map(
            json.loads, na_action="ignore"
        )
        self.features = Features(features)
        self.clip_index = pd.read_parquet(root / "clip_index.parquet")

    @contextmanager
    def open_file(self, filename, mode="rb", maybe_stream=False):
        with (self.root / filename).open(mode) as file:
            yield file


class ReplayCamera:
    """Decode video forward once and retain the frames in the current history window."""

    def __init__(self, reader):
        self.timestamps = reader.timestamps
        self.reader = reader
        self.decoder = reader.container.decode(video=0)
        self.frames = {}
        self.first_index = self.next_index = 0

    def decode_images_from_timestamps(self, requested):
        indices = self.timestamps.searchsorted(requested, side="right") - 1
        first, last = int(indices[0]), int(indices[-1])
        for index in range(self.first_index, first):
            self.frames.pop(index, None)
        self.first_index = first
        while self.next_index <= last:
            frame = next(self.decoder, None)
            if frame is None:
                raise ValueError(f"Video ended before camera frame {self.next_index}")
            # The SDK maps constant-rate video frame numbers to its timestamp table.
            if frame.pts is None:
                raise ValueError(f"Video PTS is missing for camera frame {self.next_index}")
            pts_offset = frame.pts - self.reader.start_time_pts
            if round(pts_offset / self.reader.pts_per_frame) != self.next_index:
                raise ValueError(f"Video PTS does not match camera frame {self.next_index}")
            if self.next_index >= first:
                self.frames[self.next_index] = frame
            self.next_index += 1
        images = np.stack([self.frames[index].to_ndarray(format="rgb24") for index in indices])
        return images, self.timestamps[indices]


class ClipFeatures:
    """Reuse each SDK video reader and ego interpolator across one clip."""

    def __init__(self, dataset, clip_id, cleanup):
        self.features = dataset.features
        self.revision = dataset.revision
        self.readers = {}
        for _, name in _CAMERAS:
            feature = getattr(self.features.CAMERA, name)
            reader = dataset.get_clip_feature(clip_id, feature)
            cleanup.callback(reader.close)
            camera = ReplayCamera(reader)
            cleanup.callback(camera.decoder.close)
            self.readers[feature] = camera
        ego = self.features.LABELS.EGOMOTION
        self.readers[ego] = dataset.get_clip_feature(clip_id, ego)

    def get_clip_feature(self, clip_id, feature, maybe_stream=False):
        return self.readers[feature]

    def frame_window(self):
        timestamps = self.readers[REFERENCE_CAMERA].timestamps
        ego_start, ego_end = self.readers[self.features.LABELS.EGOMOTION].time_range
        lower = max(_MIN_DRIVING_T0_US, ego_start - _DRIVING_HISTORY_OFFSETS_US[0])
        upper = ego_end - _DRIVING_HISTORY_OFFSETS_US[-1]
        for camera_id, name in _CAMERAS:
            reader = self.readers[getattr(self.features.CAMERA, name)]
            offsets = _DRIVING_CAMERA_OFFSETS_US[camera_id]
            lower = max(lower, reader.timestamps[0] - offsets[0])
            upper = min(upper, reader.timestamps[-1] - offsets[-1])
        first = int(timestamps.searchsorted(lower, side="left"))
        stop = max(first, int(timestamps.searchsorted(upper, side="right")))
        return timestamps, first, stop


class FrameTimer:
    """Measure non-overlapping wall times, waiting for CUDA at each boundary."""

    def __init__(self, device):
        self.device = device
        self.stage = None
        self.started = self.changed_at = 0.0
        self.seconds = {}

    def mark(self, stage):
        if stage == self.stage:
            return
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        if self.stage is None:
            self.started = now
            self.seconds.clear()
        else:
            self.seconds[self.stage] = self.seconds.get(self.stage, 0.0) + now - self.changed_at
        self.stage, self.changed_at = stage, now

    def vision_start(self, _module, _inputs):
        self.mark("vision_encode")

    def vision_end(self, _module, _inputs, _output):
        self.mark("prefill")

    def finish(self):
        self.mark(None)
        phases = self.seconds | {
            "encode": self.seconds.get("input_encode", 0.0)
            + self.seconds.get("vision_encode", 0.0),
            "total": self.changed_at - self.started,
        }
        return {name: round(1000 * elapsed, 3) for name, elapsed in phases.items()}


def run_frame(model, processor, clip, frame, settings, device, timer, output):
    try:
        timer.mark("load")
        data = load_physical_aiavdataset(
            frame["clip_id"],
            frame["t0_us"],
            nav_text=frame["nav_text"],
            avdi=clip,
            maybe_stream=False,
        )
        timer.mark("input_encode")
        inputs = prepare_model_inputs(data, model.config, model.tokenizer, processor=processor)
        xyz, rot, extra = predict(
            model,
            to_device(inputs, device=device),
            settings,
            str(device),
            stage_callback=timer.mark,
        )
        validate_predictions(xyz, rot, settings["num_traj_sets"], settings["num_traj_samples"])
        tensors = {
            "pred_xyz": xyz.float().cpu().contiguous(),
            "pred_rot": rot.float().cpu().contiguous(),
            "generated_ids": extra["generated_ids"].cpu().contiguous(),
        }
        frame["cot"] = extra["cot"].tolist()
    except ValueError as error:
        frame.update(status="failed", error=str(error), timings_ms=timer.finish())
        return

    frame["timings_ms"] = timer.finish()
    destination = Path("predictions") / frame["clip_id"] / f"{frame['t0_us']}.safetensors"
    path = output / destination
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    save_file(tensors, str(temporary))
    temporary.replace(path)
    frame.update(status="ok", prediction=str(destination))


def replay_clip(
    dataset, clip_id, navigation, model, processor, settings, device, timer, args, report
):
    counts = {"clip_id": clip_id, "attempted": 0, "ok": 0, "failed": 0}
    report["clips"].append(counts)
    with ExitStack() as cleanup:
        try:
            clip = ClipFeatures(dataset, clip_id, cleanup)
            timestamps, first, stop = clip.frame_window()
        except (FileNotFoundError, KeyError, ValueError) as error:
            counts["error"] = str(error)
            return
        eligible = timestamps[first:stop]
        nav_times, nav_texts = navigation
        nav_indices = nav_times.searchsorted(eligible, side="right") - 1
        with_nav = int(nav_indices.searchsorted(0, side="left"))
        counts.update(
            reference_frames=len(timestamps),
            skipped_sensor_window=len(timestamps) - len(eligible),
            skipped_no_navigation=with_nav,
            eligible_frames=len(eligible) - with_nav,
        )
        print(
            f"{clip_id}: {counts['eligible_frames']}/{len(timestamps)} frames eligible", flush=True
        )
        for index in range(with_nav, len(eligible)):
            nav_index = nav_indices[index]
            frame = {
                "clip_id": clip_id,
                "frame_index": first + index,
                "t0_us": int(eligible[index]),
                "nav_timestamp_us": int(nav_times[nav_index]),
                "nav_text": str(nav_texts[nav_index]),
            }
            run_frame(model, processor, clip, frame, settings, device, timer, args.output)
            report["frames"].append(frame)
            counts["attempted"] += 1
            counts[frame["status"]] += 1
            attempted = len(report["frames"])
            if attempted == 1 or attempted % 100 == 0:
                print(f"{attempted} frames processed", flush=True)
                save_report(args.output, report)
            if args.max_frames is not None and attempted >= args.max_frames:
                break


def save_report(output, report):
    passed = [frame["timings_ms"] for frame in report["frames"] if frame["status"] == "ok"]
    summary = {}
    for name in TIMING_STAGES:
        values = np.array([frame[name] for frame in passed])
        if len(values):
            summary[name] = {
                "mean": round(float(values.mean()), 3),
                "p50": round(float(np.percentile(values, 50)), 3),
                "p95": round(float(np.percentile(values, 95)), 3),
            }
    report.update(
        successful_frames=len(passed),
        failed_frames=len(report["frames"]) - len(passed),
        timing_summary_ms=summary,
    )
    temporary = output / "report.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "report.json")


def replay(args, device):
    dataset = LocalChunk(args.data_root)
    plan_chunk = dataset.plan.get("chunk")
    chunk = args.chunk if args.chunk is not None else plan_chunk
    if chunk is None:
        raise ValueError("Specify --chunk when the data root has no plan.json chunk ID")
    if plan_chunk is not None and chunk != plan_chunk:
        raise ValueError(
            f"{dataset.root} contains chunk {plan_chunk}, but --chunk selected {chunk}"
        )
    index = dataset.clip_index
    clip_ids = index.index[index["chunk"].eq(chunk) & index["clip_is_valid"].eq(True)].tolist()
    if not clip_ids:
        raise ValueError(f"Chunk {chunk} has no valid clips")
    navigation = pd.read_parquet(
        dataset.root / "navigation/navigation.parquet",
        columns=["clip_id", "timestamp", "nav_text"],
        filters=[("clip_id", "in", clip_ids)],
    ).dropna(subset=["timestamp", "nav_text"])
    navigation = navigation[navigation["nav_text"].str.strip().ne("")]
    nav_by_clip = {
        clip_id: (rows["timestamp"].to_numpy(), rows["nav_text"].to_numpy())
        for clip_id, rows in navigation.sort_values("timestamp", kind="stable").groupby("clip_id")
    }

    settings = dict(
        seed=43,
        top_p=0.98,
        top_k=None,
        temperature=0.6,
        num_traj_sets=1,
        num_traj_samples=1,
        max_generation_length=args.max_generation_length,
        diffusion_kwargs={"inference_step": 10},
    )
    args.output.mkdir(parents=True, exist_ok=True)
    gpu_properties = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    report = {
        "status": "running",
        "chunk": int(chunk),
        "data_root": str(args.data_root.resolve()),
        "dataset_revision": dataset.revision,
        "reference_camera": REFERENCE_CAMERA,
        "valid_clips": len(clip_ids),
        "model_id": args.model_id,
        "device": str(device),
        "device_name": gpu_properties.name if gpu_properties else "cpu",
        "gpu_uuid": str(gpu_properties.uuid) if gpu_properties else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "dtype": args.dtype,
        "settings": settings,
        "max_frames": args.max_frames,
        "timing_clock": "Wall time in milliseconds with CUDA synchronization at stage boundaries",
        "timing_stages": TIMING_STAGES,
        "clips": [],
        "frames": [],
    }
    save_report(args.output, report)
    try:
        model, loading_info = load_model(
            args.model_id,
            device=str(device),
            dtype=args.dtype,
            local_files_only=args.local_files_only,
        )
        processor = get_processor(model.tokenizer, model.config)
        report["loading_info"] = _json_value(loading_info)
        timer = FrameTimer(device)
        vision = model.vlm.model.visual
        with ExitStack() as cleanup:
            cleanup.callback(vision.register_forward_pre_hook(timer.vision_start).remove)
            cleanup.callback(vision.register_forward_hook(timer.vision_end).remove)
            empty_nav = (np.empty(0, dtype=np.int64), ())
            for clip_id in clip_ids:
                replay_clip(
                    dataset,
                    clip_id,
                    nav_by_clip.get(clip_id, empty_nav),
                    model,
                    processor,
                    settings,
                    device,
                    timer,
                    args,
                    report,
                )
                save_report(args.output, report)
                if args.max_frames is not None and len(report["frames"]) >= args.max_frames:
                    report["status"] = "frame_limit_reached"
                    break
            else:
                report["status"] = "complete"
        if not report["successful_frames"]:
            raise RuntimeError(f"No successful predictions. See {args.output / 'report.json'}")
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save_report(args.output, report)
    print(
        f"Saved {report['successful_frames']} predictions to {args.output / 'report.json'}",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        help=f"Chunk directory or its parent (default: {LAB_DATA_ROOT}, with a local fallback)",
    )
    parser.add_argument(
        "--chunk", type=int, help=f"Chunk ID (default: {DEFAULT_CHUNK} for a parent directory)"
    )
    parser.add_argument(
        "--model-id", required=True, help="Local checkpoint directory or Hugging Face ID"
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Report and prediction directory")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--device", help="cpu or cuda[:index] (default: cuda:0)")
    execution.add_argument(
        "--gpu", type=int, help="Logical CUDA index, equivalent to --device cuda:N"
    )
    parser.add_argument("--dtype", choices=("bfloat16", "float32"))
    parser.add_argument("--max-generation-length", type=int, default=256)
    parser.add_argument("--max-frames", type=int, help="Limit attempted frames for a short run")
    args = parser.parse_args(argv)
    if args.max_generation_length <= 0 or (args.max_frames is not None and args.max_frames <= 0):
        parser.error("Frame and generation limits must be positive")
    if args.chunk is not None and args.chunk < 0:
        parser.error("--chunk must be nonnegative")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    selected_device = f"cuda:{args.gpu}" if args.gpu is not None else args.device or "cuda:0"
    try:
        device = torch.device(selected_device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must be cpu or cuda[:index]")
    if device.type == "cuda":
        gpu = 0 if device.index is None else device.index
        visible = torch.cuda.device_count()
        if not torch.cuda.is_available() or not visible:
            parser.error("CUDA is unavailable. Check GPU visibility or select --device cpu.")
        if gpu >= visible:
            parser.error(
                f"CUDA index {gpu} is unavailable. Visible logical indices are 0–{visible - 1}."
            )
        device = torch.device("cuda", gpu)
        try:
            torch.cuda.set_device(device)
        except RuntimeError as error:
            parser.error(f"Could not select {device}. Check GPU health and visibility. {error}")
    if args.dtype is None:
        args.dtype = "bfloat16" if device.type == "cuda" else "float32"
    if args.data_root is None:
        args.data_root = LAB_DATA_ROOT if LAB_DATA_ROOT.is_dir() else LOCAL_DATA_ROOT
    args.data_root = args.data_root.expanduser()
    if not (
        (args.data_root / "clip_index.parquet").is_file()
        or args.data_root.name.startswith("chunk-")
    ):
        if args.chunk is None:
            args.chunk = DEFAULT_CHUNK
        args.data_root /= f"chunk-{args.chunk:04d}"
    if not (args.data_root / "clip_index.parquet").is_file():
        parser.error(
            f"Missing clip_index.parquet in {args.data_root}. Check --data-root and --chunk."
        )
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = REPO / "outputs" / f"continuous-{stamp}"
    replay(args, device)


if __name__ == "__main__":
    main()
