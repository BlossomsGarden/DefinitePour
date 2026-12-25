"""Validate S2 episode annotations and expand physical rows into segment rows."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _integer(value: object, path: Path, field: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{path}: {field} must be an integer, got {value!r}")
    return value


def load_segment_rows(path: Path, dataset_name: str, fps: float, episodes: pd.DataFrame) -> pd.DataFrame:
    """Expand annotated episodes while retaining their physical shard offsets.

    ``end_frame`` is the last observation, while its action is excluded. The
    first segment additionally excludes video at the shared cut observation.

    Args:
        path: Annotation JSON path.
        dataset_name: Name of the physical LeRobot bucket.
        fps: Frame rate from the bucket metadata.
        episodes: Split-filtered physical episode index with offset columns.

    Returns:
        Episode rows with segment-local lengths and physical offset metadata.

    Raises:
        ValueError: If the annotations disagree with the bucket or episode index.
    """
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("dataset") != dataset_name:
        raise ValueError(f"{path}: dataset {payload.get('dataset')!r} does not match {dataset_name!r}")
    if float(payload.get("fps", -1)) != fps:
        raise ValueError(f"{path}: fps does not match bucket fps={fps}")
    annotations = {
        _integer(item["episode_index"], path, "episode_index"): item
        for item in payload["episodes"]
    }
    if len(annotations) != len(payload["episodes"]):
        raise ValueError(f"{path}: duplicate episode_index")
    if episodes.empty:
        return episodes.copy()
    missing = set(episodes["episode_index"].astype(int)) - set(annotations)
    if missing:
        raise ValueError(f"{path}: missing annotations for episode_index {sorted(missing)}")
    rows = []
    for _, physical in episodes.iterrows():
        episode_index = int(physical["episode_index"])
        item = annotations[episode_index]
        length = int(physical["length"])
        if _integer(item["length"], path, "length") != length:
            raise ValueError(f"{path}: episode {episode_index} length mismatch ({item['length']} != {length})")
        cut = _integer(item["cut_frame"], path, "cut_frame")
        segments = item["segments"]
        if not 0 < cut < length - 1 or len(segments) != 2:
            raise ValueError(f"{path}: episode {episode_index} requires two segments and an interior cut")
        bounds = [
            (
                _integer(segment["start_frame"], path, "start_frame"),
                _integer(segment["end_frame"], path, "end_frame"),
            )
            for segment in segments
        ]
        if bounds != [
            (0, cut), (cut, length - 1)
        ]:
            raise ValueError(f"{path}: episode {episode_index} segment boundaries disagree with cut_frame")
        for stage, segment in enumerate(segments):
            raw_prompt = segment["prompt"]
            if not isinstance(raw_prompt, str) or not raw_prompt.strip():
                raise ValueError(f"{path}: episode {episode_index} stage {stage} has an empty prompt")
            prompt = raw_prompt.strip()
            start = segment["start_frame"]
            end = segment["end_frame"]
            row = physical.to_dict()
            row["length"] = end - start + 1
            row["_segment_start"] = start
            row["_segment_stage"] = stage
            row["_segment_action_count"] = end - start
            row["_segment_video_count"] = end - start if stage == 0 else end - start + 1
            row["_segment_prompt"] = prompt
            rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)
