from __future__ import annotations

import base64
import json
import os
import random
import time
import traceback
from bisect import bisect_left
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import h5py
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_from_directory
from PIL import Image


VIEWER_DIR = Path(__file__).resolve().parent
ROOT_DIR = VIEWER_DIR.parent
DATASETS_FILE = VIEWER_DIR / "datasets.json"

app = Flask(__name__, static_folder=None)
_row_count_cache: dict[str, tuple[int, int, int]] = {}


def load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def save_json_file(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_datasets() -> list[dict[str, Any]]:
    payload = load_json_file(DATASETS_FILE, {"datasets": []})
    return list(payload.get("datasets", []))


def get_dataset_or_404(dataset_id: str) -> dict[str, Any]:
    for dataset in load_datasets():
        if dataset.get("id") == dataset_id:
            return dataset
    abort(404, description=f"Dataset not found: {dataset_id}")


def safe_local_path(dataset: dict[str, Any], relative_path: str) -> Path:
    dataset_root = (ROOT_DIR / dataset["root"]).resolve()
    normalized = (dataset_root / relative_path).resolve()
    if dataset_root != normalized and dataset_root not in normalized.parents:
        abort(400, description="Invalid local path")
    return normalized


def make_episode_name(index: int) -> str:
    return f"episode_{index}.hdf5"


def parse_episode_index(episode_name: str) -> int:
    stem = Path(episode_name).stem
    if not stem.startswith("episode_"):
        abort(400, description=f"Invalid episode name: {episode_name}")
    return int(stem.split("_", 1)[1])


def get_episode_path(dataset: dict[str, Any], episode_name: str) -> Path:
    path = safe_local_path(dataset, episode_name)
    if not path.exists():
        abort(404, description=f"Episode not found: {episode_name}")
    return path


def get_cached_row_count(path: Path) -> int:
    stat = path.stat()
    cache_key = str(path)
    cached = _row_count_cache.get(cache_key)
    if cached and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    with h5py.File(path, "r") as handle:
        row_count = get_row_count(handle)
    _row_count_cache[cache_key] = (stat.st_mtime_ns, stat.st_size, row_count)
    return row_count


def invalidate_episode_cache(path: Path) -> None:
    _row_count_cache.pop(str(path), None)


def list_episode_names(dataset: dict[str, Any]) -> list[str]:
    root = safe_local_path(dataset, ".")
    return sorted(path.name for path in root.glob("episode_*.hdf5"))


def read_task_catalog(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    root = safe_local_path(dataset, ".")
    flat_path = root / "instructions.json"
    payload = load_json_file(flat_path, {})
    tasks = []
    for index, prompt in enumerate(payload.get("instructions", [])):
        text = str(prompt).strip()
        if not text:
            continue
        tasks.append(
            {
                "task_index": index,
                "key": f"task_{index}",
                "label": f"task_{index}",
                "task": text,
                "prompts": [text],
            }
        )
    if tasks:
        return tasks

    atomic_path = root / "instructions_lzc_mod.json"
    if atomic_path.exists():
        payload = load_json_file(atomic_path, {})
        instructions = payload.get("instructions", {})
        for index, (key, prompts) in enumerate(instructions.items()):
            prompt_list = [str(item) for item in prompts if str(item).strip()]
            tasks.append(
                {
                    "task_index": index,
                    "key": key,
                    "label": key,
                    "task": prompt_list[0] if prompt_list else key,
                    "prompts": prompt_list,
                }
            )
    return tasks


def read_marker_info(dataset: dict[str, Any]) -> dict[str, dict[str, int]]:
    payload = load_json_file(safe_local_path(dataset, "info.json"), {})
    output: dict[str, dict[str, int]] = {}
    for episode_key, markers in payload.items():
        if not isinstance(markers, dict):
            continue
        output[episode_key] = {str(key): int(value) for key, value in markers.items()}
    return output


def save_marker_info(dataset: dict[str, Any], payload: dict[str, dict[str, int]]) -> None:
    save_json_file(safe_local_path(dataset, "info.json"), payload)


def iter_datasets(handle: h5py.File) -> list[tuple[str, h5py.Dataset]]:
    output: list[tuple[str, h5py.Dataset]] = []

    def visitor(name: str, obj: h5py.Dataset | h5py.Group) -> None:
        if not isinstance(obj, h5py.Dataset):
            return
        if name.startswith("viewer_meta/"):
            return
        output.append((name, obj))

    handle.visititems(visitor)
    return output


def looks_like_image_dataset(dataset: h5py.Dataset, row_count: int) -> bool:
    if dataset.ndim < 3 or int(dataset.shape[0]) != row_count:
        return False
    if dataset.dtype.kind not in {"u", "i", "f"}:
        return False
    tail = tuple(int(value) for value in dataset.shape[1:])
    if len(tail) == 2:
        return True
    if len(tail) == 3 and (tail[-1] in {1, 3, 4} or tail[0] in {1, 3, 4}):
        return True
    return False


def detect_row_count(handle: h5py.File) -> int:
    counts: dict[int, int] = {}
    for _, dataset in iter_datasets(handle):
        if dataset.ndim < 1:
            continue
        if int(dataset.shape[0]) <= 1:
            continue
        count = int(dataset.shape[0])
        counts[count] = counts.get(count, 0) + 1
    if not counts:
        abort(400, description="No time-series datasets found in HDF5 file")
    return max(counts.items(), key=lambda item: (item[1], item[0]))[0]


def find_numeric_features(handle: h5py.File) -> dict[str, h5py.Dataset]:
    row_count = detect_row_count(handle)
    output: dict[str, h5py.Dataset] = {}
    preferred = {
        "action",
        "base_action",
        "observations/qpos",
        "observations/qvel",
        "observations/effort",
    }
    for key, dataset in iter_datasets(handle):
        if int(dataset.shape[0]) != row_count:
            continue
        if looks_like_image_dataset(dataset, row_count):
            continue
        if dataset.dtype.kind not in {"i", "u", "f", "b"}:
            continue
        if dataset.ndim < 2 and key not in preferred:
            continue
        output[key] = dataset
    return dict(sorted(output.items(), key=lambda item: (item[0] not in preferred, item[0])))


def find_image_keys(handle: h5py.File) -> list[str]:
    row_count = detect_row_count(handle)
    return sorted(
        key
        for key, dataset in iter_datasets(handle)
        if looks_like_image_dataset(dataset, row_count)
    )


def to_feature_name(path: str) -> str:
    mapping = {
        "action": "action",
        "base_action": "base_action",
        "observations/qpos": "observation.state",
        "observations/qvel": "observation.velocity",
        "observations/effort": "observation.effort",
    }
    return mapping.get(path, path.replace("/", "."))


def get_row_count(handle: h5py.File) -> int:
    return detect_row_count(handle)


def encode_image_to_data_url(array: np.ndarray, width: int, quality: int) -> str:
    encoded = encode_image_bytes(array, width, quality)
    payload = base64.b64encode(encoded).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def encode_image_bytes(array: np.ndarray, width: int, quality: int) -> bytes:
    image = np.asarray(array)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    elif image.ndim != 3:
        abort(500, description="Expected 2D or 3D image array")
    if image.shape[0] in {1, 3} and image.shape[-1] not in {1, 3}:
        image = np.transpose(image, (1, 2, 0))
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    image = np.ascontiguousarray(image.astype(np.uint8))
    pil_image = Image.fromarray(image)
    if width > 0 and pil_image.width > width:
        height = max(1, round(pil_image.height * (width / pil_image.width)))
        pil_image = pil_image.resize((width, height), Image.Resampling.BILINEAR)
    from io import BytesIO

    buffer = BytesIO()
    pil_image.save(buffer, format="JPEG", quality=quality, optimize=False)
    return buffer.getvalue()


def normalize_task_indices(values: Any, row_count: int) -> list[int]:
    if values is None:
        return []
    output = [int(item) for item in list(values)]
    if len(output) != row_count:
        return []
    return output


def build_default_task_indices(dataset: dict[str, Any], episode_name: str, row_count: int) -> list[int]:
    task_catalog = read_task_catalog(dataset)
    if not task_catalog:
        return [0] * row_count
    episode_index = parse_episode_index(episode_name)
    rng = random.Random(episode_index)
    selected_task_index = rng.randrange(len(task_catalog))
    return [selected_task_index] * row_count


def read_viewer_task_indices(handle: h5py.File, row_count: int) -> list[int]:
    if "viewer_meta/task_index" not in handle:
        return []
    return normalize_task_indices(handle["viewer_meta/task_index"][:], row_count)  # type: ignore[index]


def get_effective_task_indices(dataset: dict[str, Any], episode_name: str, handle: h5py.File, row_count: int) -> list[int]:
    task_indices = read_viewer_task_indices(handle, row_count)
    if task_indices:
        return task_indices
    return build_default_task_indices(dataset, episode_name, row_count)


def get_dataset_meta(dataset: dict[str, Any]) -> dict[str, Any]:
    episodes = list_episode_names(dataset)
    if not episodes:
        abort(400, description=f"No HDF5 episodes found in {dataset['root']}")

    sample_path = get_episode_path(dataset, episodes[0])
    with h5py.File(sample_path, "r") as handle:
        numeric = find_numeric_features(handle)
        image_keys = find_image_keys(handle)
        features = {}
        for path, ds in numeric.items():
            features[to_feature_name(path)] = {
                "dtype": str(ds.dtype),
                "shape": list(ds.shape[1:]),
            }
        for path in image_keys:
            ds = handle[path]
            features[path.replace("/", ".")] = {
                "dtype": "image",
                "shape": list(ds.shape[1:]),
            }

    total_frames = sum(get_cached_row_count(get_episode_path(dataset, name)) for name in episodes)

    tasks = read_task_catalog(dataset)
    return {
        "id": dataset["id"],
        "label": dataset.get("label") or dataset["id"],
        "root": dataset["root"],
        "displayFps": int(dataset.get("displayFps") or 30),
        "features": features,
        "tasks": tasks,
        "totalEpisodes": len(episodes),
        "totalFrames": None,
        "imageKeys": [path.replace("/", ".") for path in image_keys],
    }


def load_episode_rows(dataset: dict[str, Any], episode_name: str) -> dict[str, Any]:
    path = get_episode_path(dataset, episode_name)
    display_fps = int(dataset.get("displayFps") or 30)
    with h5py.File(path, "r") as handle:
        row_count = get_row_count(handle)
        task_indices = get_effective_task_indices(dataset, episode_name, handle, row_count)
        numeric_features = find_numeric_features(handle)
        feature_data = {
            to_feature_name(feature_path): handle[feature_path][:].tolist()
            for feature_path in numeric_features
        }
        episode_index = parse_episode_index(episode_name)
        row_meta = [
            {
                "timestamp": row_index / display_fps,
                "frame_index": row_index,
                "episode_index": episode_index,
                "index": row_index,
                "task_index": task_indices[row_index],
                "originalRow": row_index,
            }
            for row_index in range(row_count)
        ]
        image_keys = [path.replace("/", ".") for path in find_image_keys(handle)]

    return {
        "rowCount": row_count,
        "rowMeta": row_meta,
        "featureData": feature_data,
        "imageKeys": image_keys,
    }


def read_episode_frames(dataset: dict[str, Any], episode_name: str, start: int, count: int, width: int, quality: int) -> dict[str, Any]:
    path = get_episode_path(dataset, episode_name)
    with h5py.File(path, "r") as handle:
        row_count = get_row_count(handle)
        if start < 0 or start >= row_count:
            abort(400, description="start out of range")
        count = max(1, min(count, 48))
        end = min(start + count, row_count)
        image_keys = find_image_keys(handle)
        frames = []
        for row_index in range(start, end):
            images = {}
            for key in image_keys:
                images[key.replace("/", ".")] = {
                    "src": encode_image_to_data_url(handle[key][row_index], width, quality)
                }
            frames.append({"rowIndex": row_index, "images": images})
    return {"frames": frames}


def stream_episode_frames(dataset: dict[str, Any], episode_name: str, image_key: str, start: int, fps: int, width: int, quality: int):
    hdf5_key = image_key.replace(".", "/")
    path = get_episode_path(dataset, episode_name)

    def generate():
        with h5py.File(path, "r") as handle:
            if hdf5_key not in handle:
                abort(404, description=f"Image key not found: {image_key}")
            image_ds = handle[hdf5_key]
            row_count = int(image_ds.shape[0])
            row_index = max(0, min(start, max(row_count - 1, 0)))
            delay = 1.0 / max(fps, 1)
            while row_index < row_count:
                jpg = encode_image_bytes(image_ds[row_index], width, quality)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n" +
                    jpg + b"\r\n"
                )
                row_index += 1
                time.sleep(delay)

    return generate()


def create_dataset_like(src: h5py.Dataset, parent: h5py.Group, name: str, first_dim: int) -> h5py.Dataset:
    shape = (first_dim, *src.shape[1:])
    kwargs: dict[str, Any] = {}
    if src.chunks:
        kwargs["chunks"] = (min(src.chunks[0], max(first_dim, 1)), *src.chunks[1:])
    if src.compression:
        kwargs["compression"] = src.compression
    if src.compression_opts is not None:
        kwargs["compression_opts"] = src.compression_opts
    if src.shuffle:
        kwargs["shuffle"] = src.shuffle
    if src.fletcher32:
        kwargs["fletcher32"] = src.fletcher32
    dataset = parent.create_dataset(name, shape=shape, dtype=src.dtype, **kwargs)
    for key, value in src.attrs.items():
        dataset.attrs[key] = value
    return dataset


def contiguous_ranges(indices: list[int]) -> list[tuple[int, int]]:
    if not indices:
        return []
    ranges: list[tuple[int, int]] = []
    start = indices[0]
    previous = indices[0]
    for value in indices[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    return ranges


def copy_with_row_filter(src_group: h5py.Group, dst_group: h5py.Group, keep_rows: list[int], row_count: int) -> None:
    for key, value in src_group.attrs.items():
        dst_group.attrs[key] = value
    for name, item in src_group.items():
        if isinstance(item, h5py.Group):
            child = dst_group.create_group(name)
            copy_with_row_filter(item, child, keep_rows, row_count)
            continue
        if item.ndim > 0 and int(item.shape[0]) == row_count:
            dst = create_dataset_like(item, dst_group, name, len(keep_rows))
            dst_offset = 0
            for start, end in contiguous_ranges(keep_rows):
                length = end - start + 1
                dst[dst_offset:dst_offset + length] = item[start:end + 1]
                dst_offset += length
            continue
        src_group.copy(name, dst_group, name=name)


def ensure_viewer_meta(handle: h5py.File, row_count: int, episode_index: int, fps: int, task_indices: list[int]) -> None:
    group = handle.require_group("viewer_meta")
    datasets = {
        "frame_index": np.arange(row_count, dtype=np.int64),
        "index": np.arange(row_count, dtype=np.int64),
        "episode_index": np.full(row_count, episode_index, dtype=np.int64),
        "timestamp": np.arange(row_count, dtype=np.float32) / max(fps, 1),
        "task_index": np.asarray(task_indices, dtype=np.int64),
    }
    for name, values in datasets.items():
        if name in group:
            del group[name]
        group.create_dataset(name, data=values)


def remap_markers(markers: dict[str, int], keep_rows: list[int], new_length: int) -> dict[str, int]:
    if not markers or not keep_rows:
        return {}
    remapped: OrderedDict[str, int] = OrderedDict()
    for key, old_value in markers.items():
        old_index = int(old_value)
        position = bisect_left(keep_rows, old_index)
        if position < len(keep_rows) and keep_rows[position] == old_index:
            remapped[key] = position
        else:
            remapped[key] = min(max(position, 0), max(new_length - 1, 0))
    return dict(remapped)


def save_full_episode_edits(dataset: dict[str, Any], episode_name: str, keep_rows: list[int], task_indices: list[int]) -> dict[str, Any]:
    path = get_episode_path(dataset, episode_name)
    episode_index = parse_episode_index(episode_name)
    fps = int(dataset.get("displayFps") or 30)
    with h5py.File(path, "r") as source:
        row_count = get_row_count(source)
        if len(keep_rows) != len(task_indices):
            abort(400, description="keepRows and taskIndices length mismatch")
        if not keep_rows:
            abort(400, description="No rows remaining; use delete episode instead")
        if sorted(set(keep_rows)) != keep_rows:
            abort(400, description="keepRows must be strictly increasing unique row indices")
        if keep_rows[0] < 0 or keep_rows[-1] >= row_count:
            abort(400, description="keepRows out of range")

        rewrite_required = len(keep_rows) != row_count or keep_rows != list(range(row_count))
        if rewrite_required:
            temp_path = path.with_suffix(".tmp.hdf5")
            with h5py.File(temp_path, "w") as target:
                copy_with_row_filter(source, target, keep_rows, row_count)
                ensure_viewer_meta(target, len(keep_rows), episode_index, fps, [int(value) for value in task_indices])
            temp_path.replace(path)
            invalidate_episode_cache(path)
        else:
            pass

    if not rewrite_required:
        with h5py.File(path, "r+") as target:
            ensure_viewer_meta(target, len(keep_rows), episode_index, fps, [int(value) for value in task_indices])
        invalidate_episode_cache(path)

    marker_info = read_marker_info(dataset)
    episode_key = Path(episode_name).stem
    if episode_key in marker_info:
        marker_info[episode_key] = remap_markers(marker_info[episode_key], keep_rows, len(keep_rows))
        save_marker_info(dataset, marker_info)

    return {"rowCount": len(keep_rows), "episode": episode_name}


def delete_whole_episode(dataset: dict[str, Any], episode_name: str) -> dict[str, Any]:
    path = get_episode_path(dataset, episode_name)
    path.unlink()
    invalidate_episode_cache(path)

    marker_info = read_marker_info(dataset)
    marker_info.pop(Path(episode_name).stem, None)
    save_marker_info(dataset, marker_info)
    return {"deletedEpisode": episode_name}


@app.get("/")
def root() -> Response:
    return send_from_directory(VIEWER_DIR, "index.html")


@app.get("/hdf5_viewer/")
def viewer_index() -> Response:
    return send_from_directory(VIEWER_DIR, "index.html")


@app.get("/hdf5_viewer/<path:asset_path>")
def viewer_assets(asset_path: str) -> Response:
    return send_from_directory(VIEWER_DIR, asset_path)


@app.get("/api/datasets")
def api_datasets() -> Response:
    try:
        return jsonify({"datasets": load_datasets()})
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.get("/api/datasets/<dataset_id>/meta")
def api_dataset_meta(dataset_id: str) -> Response:
    try:
        dataset = get_dataset_or_404(unquote(dataset_id))
        meta = get_dataset_meta(dataset)
        return jsonify(meta)
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.get("/api/datasets/<dataset_id>/episodes")
def api_dataset_episodes(dataset_id: str) -> Response:
    try:
        dataset = get_dataset_or_404(unquote(dataset_id))
        tasks = {int(item["task_index"]): item["task"] for item in read_task_catalog(dataset)}
        episodes = []
        for name in list_episode_names(dataset):
            episode_path = get_episode_path(dataset, name)
            row_count = get_cached_row_count(episode_path)
            with h5py.File(episode_path, "r") as handle:
                task_indices = get_effective_task_indices(dataset, name, handle, row_count)
            unique = []
            for value in task_indices:
                if value not in unique:
                    unique.append(value)
            episodes.append(
                {
                    "episode_index": parse_episode_index(name),
                    "length": row_count,
                    "tasks": [tasks.get(value, f"task_index: {value}") for value in unique],
                }
            )
        return jsonify({"episodes": episodes})
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.get("/api/datasets/<dataset_id>/episode/<path:episode_name>/series")
def api_dataset_episode_series(dataset_id: str, episode_name: str) -> Response:
    try:
        dataset = get_dataset_or_404(unquote(dataset_id))
        return jsonify(load_episode_rows(dataset, unquote(episode_name)))
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.get("/api/datasets/<dataset_id>/episode/<path:episode_name>/frames")
def api_dataset_episode_frames(dataset_id: str, episode_name: str) -> Response:
    try:
        dataset = get_dataset_or_404(unquote(dataset_id))
        start = int(request.args.get("start", 0))
        count = int(request.args.get("count", 12))
        width = int(request.args.get("width", 360))
        quality = int(request.args.get("quality", 72))
        return jsonify(read_episode_frames(dataset, unquote(episode_name), start, count, width, quality))
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.get("/api/datasets/<dataset_id>/episode/<path:episode_name>/stream")
def api_dataset_episode_stream(dataset_id: str, episode_name: str) -> Response:
    try:
        dataset = get_dataset_or_404(unquote(dataset_id))
        image_key = str(request.args.get("imageKey") or "").strip()
        if not image_key:
            abort(400, description="imageKey is required")
        start = int(request.args.get("start", 0))
        fps = int(request.args.get("fps", int(dataset.get("displayFps") or 30)))
        width = int(request.args.get("width", 512))
        quality = int(request.args.get("quality", 55))
        response = Response(
            stream_episode_frames(dataset, unquote(episode_name), image_key, start, fps, width, quality),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.post("/api/datasets/<dataset_id>/episode/<path:episode_name>/save-edits")
def api_dataset_episode_save_edits(dataset_id: str, episode_name: str) -> Response:
    try:
        dataset = get_dataset_or_404(unquote(dataset_id))
        payload = request.get_json(force=True, silent=False) or {}
        keep_rows = payload.get("keepRows")
        task_indices = payload.get("taskIndices")
        if not isinstance(keep_rows, list) or not isinstance(task_indices, list):
            abort(400, description="keepRows and taskIndices are required lists")
        result = save_full_episode_edits(
            dataset,
            unquote(episode_name),
            [int(value) for value in keep_rows],
            [int(value) for value in task_indices],
        )
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.delete("/api/datasets/<dataset_id>/episode/<path:episode_name>")
def api_dataset_episode_delete(dataset_id: str, episode_name: str) -> Response:
    try:
        dataset = get_dataset_or_404(unquote(dataset_id))
        result = delete_whole_episode(dataset, unquote(episode_name))
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc), "trace": traceback.format_exc(), "status": 500}), 500


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(500)
def api_error(error: Any) -> Response:
    message = getattr(error, "description", str(error))
    status = getattr(error, "code", 500)
    return jsonify({"error": message, "status": status}), status


@app.errorhandler(Exception)
def api_unhandled_error(error: Exception) -> Response:
    return jsonify({"error": str(error), "trace": traceback.format_exc(), "status": 500}), 500


if __name__ == "__main__":
    port = int(os.environ.get("HDF5_VIEWER_PORT", "8082"))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
