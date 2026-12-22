"""Portable configuration shared by the GPS training notebooks."""

import os
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def configure_device():
    """Select CPU or GPU before TensorFlow initializes its devices."""
    mode = os.environ.get("GPS_DEVICE", "auto").lower()
    if mode not in {"auto", "cpu", "gpu"}:
        raise ValueError("GPS_DEVICE must be auto, cpu, or gpu")
    if mode == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif "GPS_GPU" in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["GPS_GPU"]

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if mode == "cpu":
        tf.config.set_visible_devices([], "GPU")
    elif gpus:
        # Use one GPU, retaining any scheduler-provided visibility mask.
        tf.config.set_visible_devices(gpus[0], "GPU")
        tf.config.experimental.set_memory_growth(gpus[0], True)
    elif mode == "gpu":
        raise RuntimeError("GPS_DEVICE=gpu requested, but TensorFlow found no GPU")
    print("Device:", tf.config.get_visible_devices("GPU") or "CPU")
    return tf


def _extract_missing(archive, destination, members):
    """Extract only expected dataset files, preserving existing CSVs."""
    missing = [name for name in members if not (destination / name).is_file()]
    if missing:
        with ZipFile(archive) as source:
            for name in missing:
                source.extract(name, destination)


def single_data_dir():
    folder = ROOT / "Single user"
    members = [f"USER_153/task_{task}_{split}.csv" for task in range(1, 6)
               for split in ("train", "test")]
    _extract_missing(folder / "USER_153.zip", folder, members)
    return folder / "USER_153"


def multi_data_dir():
    dataset = ROOT / "DATA"
    archive = ROOT / "DATA.zip"
    if not (dataset / "Task_Summary.csv").is_file():
        _extract_missing(archive, ROOT, ["DATA/Task_Summary.csv"])
    import pandas as pd

    summary = pd.read_csv(dataset / "Task_Summary.csv", dtype={"user_id": str})
    summary["user_id"] = summary.user_id.str.zfill(3)
    users = select_summary(summary).user_id.unique()
    members = [f"DATA/User_{user}/task_{task}_{split}.csv" for user in users
               for task in range(1, 6) for split in ("train", "test")]
    _extract_missing(archive, ROOT, members)
    return dataset


def select_summary(summary):
    requested = os.environ.get("GPS_USERS", "").strip()
    if requested:
        users = {value.strip().zfill(3) for value in requested.split(",") if value.strip()}
        summary = summary[summary.user_id.isin(users)].copy()
        if set(summary.user_id) != users:
            raise ValueError("GPS_USERS includes users absent from Task_Summary.csv")
    if summary.empty or summary.duplicated(["user_id", "task"]).any():
        raise ValueError("Expected a nonempty summary with unique user/task records")
    for user, rows in summary.groupby("user_id"):
        if set(rows.task.astype(int)) != {1, 2, 3, 4, 5}:
            raise ValueError(f"User {user} must have all five tasks")
    return summary


def output_dir(scope, method):
    root = Path(os.environ.get("GPS_RUN_DIR", ROOT / "runs")).expanduser().resolve()
    return root / scope / method
