import tomllib
from pathlib import Path

import numpy as np
from simple_pirate.serde import mmap_to_uint64

from .flotilla_pb2 import Shard


def load_cfg(path):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    worker = cfg.get("worker", {})
    if "data_path" in worker:
        worker["data_path"] = Path(path).resolve().parent / worker["data_path"]
    return cfg


def shard_config(cfg, ref, parameters) -> Shard:
    start, stop = ref["shard_start"], ref["shard_stop"]
    if type(start) is not int or type(stop) is not int:
        raise ValueError("Shard bounds must be integers")
    if stop == -1:
        stop = parameters.db_cols
    if not 0 <= start < stop <= parameters.db_cols:
        raise ValueError(
            f"Invalid shard [{start}, {stop}) for {parameters.db_cols} columns"
        )
    if not isinstance(cfg["key"], str) or not cfg["key"]:
        raise ValueError("Expected a nonempty public matrix seed")
    return Shard(
        start=start,
        stop=stop,
        entries=cfg["entries"],
        bits_per_entry=cfg["bits_per_entry"],
        key=cfg["key"].encode(),
    )


def load_database(cfg):
    """Read the complete word file or generate explicitly requested demo data."""
    if ("data_path" in cfg) == ("demo_seed" in cfg):
        raise ValueError("Specify exactly one of data_path and demo_seed")
    if "data_path" in cfg:
        return mmap_to_uint64(cfg["data_path"])
    bits = cfg["bits_per_entry"]
    words = max(1, bits // 64)
    rng = np.random.default_rng(cfg["demo_seed"])
    return rng.integers(
        0, 1 << min(bits, 64), size=cfg["entries"] * words, dtype=np.uint64
    ).astype("<u8", copy=False)
