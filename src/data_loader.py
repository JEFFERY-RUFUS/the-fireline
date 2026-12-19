"""Dataset inspection and loading for Kaggle Next Day Wildfire Spread.

IMPORTANT NOTICE:
  The Kaggle dataset (fantineh/next-day-wildfire-spread) is a PUBLIC SUBSTITUTE
  dataset (U.S. wildfires, ~1 km spatial resolution, daily time step). It has NOT
  been confirmed as satisfying the Ooty Hacks organizers' mandatory core-data
  requirement. Do NOT upsample it and claim it validates 100 m or 10-minute
  simulator forecasts.

Extensibility:
  Implement a subclass of `BaseWildfireDatasetLoader` (see `OrganizerDatasetLoader`
  stub below) to plug in the official organizer dataset later without changing
  model training or UI code.
"""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"

KAGGLE_URL = "https://www.kaggle.com/datasets/fantineh/next-day-wildfire-spread"

# Expected Kaggle Next Day Wildfire Spread feature schema (~1 km, daily, 64x64 patches)
KAGGLE_FEATURE_METADATA: dict[str, dict[str, str]] = {
    "elevation": {"unit": "m", "desc": "Terrain elevation"},
    "th": {"unit": "deg", "desc": "Wind direction"},
    "vs": {"unit": "m/s", "desc": "Wind velocity"},
    "tmmn": {"unit": "K", "desc": "Minimum daily temperature"},
    "tmmx": {"unit": "K", "desc": "Maximum daily temperature"},
    "sph": {"unit": "kg/kg", "desc": "Specific humidity"},
    "pr": {"unit": "mm", "desc": "Precipitation"},
    "pdsi": {"unit": "index", "desc": "Palmer Drought Severity Index"},
    "NDVI": {"unit": "scaled [-2000..10000]", "desc": "Normalized Difference Vegetation Index"},
    "population": {"unit": "persons/km^2", "desc": "Population density"},
    "erc": {"unit": "index", "desc": "Energy Release Component"},
    "PrevFireMask": {"unit": "mask {-1,0,1}", "desc": "Previous day fire mask (-1 unknown, 0 no fire, 1 fire)"},
    "FireMask": {"unit": "mask {-1,0,1}", "desc": "Next-day TARGET fire mask (-1 unknown, 0 no fire, 1 fire)"},
}

KAGGLE_INPUT_CANDIDATES: list[str] = [
    "elevation",
    "th",
    "vs",
    "tmmn",
    "tmmx",
    "sph",
    "pr",
    "pdsi",
    "NDVI",
    "population",
    "erc",
    "PrevFireMask",
]

MANUAL_DOWNLOAD_STEPS = f"""
Kaggle Next Day Wildfire Spread dataset was NOT found in `data/raw/`.

Public substitute URL:
  {KAGGLE_URL}

Manual download and extraction steps (no credentials requested by this app):
  1. Open {KAGGLE_URL} in your browser and download the archive (`archive.zip`).
  2. Extract the contents directly into:
       {DEFAULT_RAW_DIR}
  3. Confirm the extracted folder contains the TFRecord split files:
       - next_day_wildfire_spread_train_*.tfrecord
       - next_day_wildfire_spread_eval_*.tfrecord
       - next_day_wildfire_spread_test_*.tfrecord
     (and any accompanying README / metadata file, if present).
  4. Run the offline training/evaluation script:
       python -m src.train --data-dir data/raw
  5. Re-open the Streamlit app and inspect the "Kaggle Spread Model" tab.

NOTE: This Kaggle dataset is a PUBLIC SUBSTITUTE (U.S., ~1 km, daily intervals).
It has NOT been confirmed as satisfying the organizers' mandatory core-data
requirement, and it does NOT validate 100 m or 10-minute simulator forecasts.
""".strip()


@dataclass
class DatasetInspection:
    """Summary of what exists on disk inside `data/raw/`."""

    data_dir: str
    found: bool
    source_name: str
    readme_files: list[str] = field(default_factory=list)
    tfrecord_splits: dict[str, list[str]] = field(default_factory=dict)
    other_files: list[str] = field(default_factory=list)
    detected_features: list[str] = field(default_factory=list)
    detected_mask_values: dict[str, list[float]] = field(default_factory=dict)
    sample_patch_shape: tuple[int, int] | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "data_dir": self.data_dir,
            "found": self.found,
            "source_name": self.source_name,
            "readme_files": self.readme_files,
            "tfrecord_splits": {k: len(v) for k, v in self.tfrecord_splits.items()},
            "other_files": self.other_files,
            "detected_features": self.detected_features,
            "detected_mask_values": self.detected_mask_values,
            "sample_patch_shape": list(self.sample_patch_shape) if self.sample_patch_shape else None,
            "notes": self.notes,
        }


@dataclass
class FireSample:
    """Single 2D patch sample with input feature dict and next-day target mask."""

    sample_id: str
    split: str
    features: dict[str, np.ndarray]  # excludes target FireMask!
    target_mask: np.ndarray  # float32/int8 values in {-1, 0, 1}
    prev_fire_mask: np.ndarray  # float32/int8 values in {-1, 0, 1}


# ---------------------------------------------------------------------------
# Minimal pure-Python TFRecord + tf.train.Example protobuf parser (no TF req)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated varint in TFRecord protobuf payload")


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_float_list(buf: bytes) -> np.ndarray:
    pos = 0
    end = len(buf)
    chunks: list[np.ndarray] = []
    scalars: list[float] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            raw = buf[pos : pos + length]
            pos += length
            chunks.append(np.frombuffer(raw, dtype="<f4"))
        elif field_num == 1 and wire_type == 5:
            scalars.append(struct.unpack_from("<f", buf, pos)[0])
            pos += 4
        else:
            pos = _skip_field(buf, pos, wire_type)
    if chunks and not scalars:
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0].copy()
    if scalars and not chunks:
        return np.asarray(scalars, dtype=np.float32)
    if chunks and scalars:
        return np.concatenate([*chunks, np.asarray(scalars, dtype=np.float32)])
    return np.asarray([], dtype=np.float32)


def _parse_int64_list(buf: bytes) -> np.ndarray:
    pos = 0
    end = len(buf)
    values: list[int] = []
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            sub_end = pos + length
            while pos < sub_end:
                v, pos = _read_varint(buf, pos)
                # Convert uint64 to signed int64
                if v >= (1 << 63):
                    v -= 1 << 64
                values.append(v)
        elif field_num == 1 and wire_type == 0:
            v, pos = _read_varint(buf, pos)
            if v >= (1 << 63):
                v -= 1 << 64
            values.append(v)
        else:
            pos = _skip_field(buf, pos, wire_type)
    return np.asarray(values, dtype=np.int64)


def _parse_feature_value(buf: bytes) -> np.ndarray | None:
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 2:
            length, pos = _read_varint(buf, pos)
            payload = buf[pos : pos + length]
            pos += length
            if field_num == 2:
                return _parse_float_list(payload)
            if field_num == 3:
                return _parse_int64_list(payload).astype(np.float32)
            # field_num == 1 is BytesList; skip
        else:
            pos = _skip_field(buf, pos, wire_type)
    return None


def parse_tf_example(payload: bytes) -> dict[str, np.ndarray]:
    """Parse a serialized tf.train.Example message into {feature_name: 1D float32 array}."""
    out: dict[str, np.ndarray] = {}
    pos = 0
    end = len(payload)
    while pos < end:
        tag, pos = _read_varint(payload, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 1 and wire_type == 2:
            features_len, pos = _read_varint(payload, pos)
            f_end = pos + features_len
            while pos < f_end:
                ftag, pos = _read_varint(payload, pos)
                ffnum = ftag >> 3
                fwtype = ftag & 0x07
                if ffnum == 1 and fwtype == 2:
                    entry_len, pos = _read_varint(payload, pos)
                    e_end = pos + entry_len
                    key = ""
                    val: np.ndarray | None = None
                    while pos < e_end:
                        etag, pos = _read_varint(payload, pos)
                        efnum = etag >> 3
                        ewtype = etag & 0x07
                        if efnum == 1 and ewtype == 2:
                            klen, pos = _read_varint(payload, pos)
                            key = payload[pos : pos + klen].decode("utf-8", errors="replace")
                            pos += klen
                        elif efnum == 2 and ewtype == 2:
                            vlen, pos = _read_varint(payload, pos)
                            val = _parse_feature_value(payload[pos : pos + vlen])
                            pos += vlen
                        else:
                            pos = _skip_field(payload, pos, ewtype)
                    if key and val is not None:
                        out[key] = val
                else:
                    pos = _skip_field(payload, pos, fwtype)
        else:
            pos = _skip_field(payload, pos, wire_type)
    return out


def iter_tfrecord(path: Path, max_records: int | None = None) -> Iterator[dict[str, np.ndarray]]:
    """Yield parsed feature dictionaries from an uncompressed TFRecord file."""
    count = 0
    with path.open("rb") as fh:
        while True:
            if max_records is not None and count >= max_records:
                break
            header = fh.read(12)
            if len(header) < 12:
                break
            length = struct.unpack("<Q", header[:8])[0]
            data = fh.read(length)
            if len(data) < length:
                break
            crc_footer = fh.read(4)
            if len(crc_footer) < 4:
                break
            yield parse_tf_example(data)
            count += 1


# ---------------------------------------------------------------------------
# Abstract Dataset Loader Interface (for future organizer-data integration)
# ---------------------------------------------------------------------------

class BaseWildfireDatasetLoader(ABC):
    """Abstract interface so an organizer-provided dataset loader can be plugged in."""

    source_name: str = "base"

    @abstractmethod
    def inspect(self) -> DatasetInspection:
        """Inspect available files, splits, schema, and mask values."""

    @abstractmethod
    def load_splits(
        self,
        max_train: int = 200,
        max_val: int = 60,
        max_test: int = 100,
        seed: int = 42,
    ) -> dict[str, list[FireSample]]:
        """Load train/val/test splits without mixing pixels across splits."""


class KaggleNextDayWildfireLoader(BaseWildfireDatasetLoader):
    """Loader for Google Research's Next Day Wildfire Spread dataset from Kaggle."""

    source_name = "kaggle_next_day_wildfire_spread"

    def __init__(self, data_dir: Path | str = DEFAULT_RAW_DIR) -> None:
        self.data_dir = Path(data_dir)

    def _discover_splits(self) -> dict[str, list[Path]]:
        splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
        if not self.data_dir.exists():
            return splits
        for p in sorted(self.data_dir.rglob("*.tfrecord*")):
            name = p.name.lower()
            if "train" in name:
                splits["train"].append(p)
            elif "eval" in name or "val" in name:
                splits["val"].append(p)
            elif "test" in name:
                splits["test"].append(p)
        return splits

    def inspect(self) -> DatasetInspection:
        if not self.data_dir.exists():
            return DatasetInspection(
                data_dir=str(self.data_dir),
                found=False,
                source_name=self.source_name,
                notes=[
                    "Directory does not exist.",
                    "Kaggle dataset is a PUBLIC SUBSTITUTE — not confirmed as organizer mandatory core data.",
                ],
            )

        readme_files = [
            str(p.relative_to(self.data_dir))
            for p in sorted(self.data_dir.rglob("*"))
            if p.is_file() and p.name.lower().startswith("readme")
        ]
        splits = self._discover_splits()
        other_files = [
            str(p.relative_to(self.data_dir))
            for p in sorted(self.data_dir.rglob("*"))
            if p.is_file()
            and ".tfrecord" not in p.name.lower()
            and not p.name.lower().startswith("readme")
            and p.name != ".gitkeep"
        ]

        total_tfr = sum(len(v) for v in splits.values())
        detected_features: list[str] = []
        detected_masks: dict[str, list[float]] = {}
        patch_shape: tuple[int, int] | None = None
        notes: list[str] = [
            "Kaggle dataset is a PUBLIC SUBSTITUTE (U.S., ~1 km, daily).",
            "NOT confirmed as satisfying organizers' mandatory core-data requirement.",
        ]

        if total_tfr > 0:
            first_file = next(iter(p for lst in splits.values() for p in lst))
            try:
                sample = next(iter_tfrecord(first_file, max_records=1))
                detected_features = sorted(sample.keys())
                for mkey in ("PrevFireMask", "FireMask"):
                    if mkey in sample:
                        uniq = np.unique(sample[mkey])
                        detected_masks[mkey] = [float(x) for x in uniq.tolist()]
                        n = sample[mkey].size
                        side = int(round(np.sqrt(n)))
                        if side * side == n:
                            patch_shape = (side, side)
            except Exception as exc:
                notes.append(f"Warning: failed to inspect sample record in {first_file.name}: {exc}")

        return DatasetInspection(
            data_dir=str(self.data_dir),
            found=(total_tfr > 0),
            source_name=self.source_name,
            readme_files=readme_files,
            tfrecord_splits={k: [str(p.relative_to(self.data_dir)) for p in v] for k, v in splits.items()},
            other_files=other_files[:25],
            detected_features=detected_features,
            detected_mask_values=detected_masks,
            sample_patch_shape=patch_shape,
            notes=notes,
        )

    def _load_split_files(
        self,
        files: list[Path],
        split_name: str,
        max_examples: int,
    ) -> list[FireSample]:
        samples: list[FireSample] = []
        for path in files:
            for idx, raw in enumerate(iter_tfrecord(path)):
                if len(samples) >= max_examples:
                    return samples
                if "PrevFireMask" not in raw or "FireMask" not in raw:
                    continue
                prev_flat = raw["PrevFireMask"]
                tgt_flat = raw["FireMask"]
                n = prev_flat.size
                side = int(round(np.sqrt(n)))
                if side * side != n or tgt_flat.size != n:
                    continue
                prev_2d = prev_flat.reshape((side, side)).astype(np.float32)
                tgt_2d = tgt_flat.reshape((side, side)).astype(np.float32)

                # Never include FireMask (next-day target) in input features!
                feats: dict[str, np.ndarray] = {}
                for k, arr in raw.items():
                    if k == "FireMask":
                        continue
                    if arr.size == n:
                        feats[k] = arr.reshape((side, side)).astype(np.float32)

                samples.append(
                    FireSample(
                        sample_id=f"{path.stem}_{idx}",
                        split=split_name,
                        features=feats,
                        target_mask=tgt_2d,
                        prev_fire_mask=prev_2d,
                    )
                )
        return samples

    def load_splits(
        self,
        max_train: int = 200,
        max_val: int = 60,
        max_test: int = 100,
        seed: int = 42,
    ) -> dict[str, list[FireSample]]:
        splits = self._discover_splits()
        if not any(splits.values()):
            raise FileNotFoundError(MANUAL_DOWNLOAD_STEPS)

        # Keep official train/eval/test splits intact whenever provided.
        # (Never split randomly by pixels!)
        train_files = splits["train"]
        val_files = splits["val"]
        test_files = splits["test"]

        if train_files and (val_files or test_files):
            out = {
                "train": self._load_split_files(train_files, "train", max_train),
                "val": self._load_split_files(val_files, "val", max_val) if val_files else [],
                "test": self._load_split_files(test_files, "test", max_test) if test_files else [],
            }
            # If only train+test or train+val exist, split train deterministically by example
            # (never by pixel) to fill missing split.
            if not out["val"] and len(out["train"]) >= 5:
                rng = np.random.default_rng(seed)
                perm = rng.permutation(len(out["train"]))
                n_val = max(1, min(max_val, len(out["train"]) // 5))
                val_idx = set(perm[:n_val].tolist())
                new_train = [s for i, s in enumerate(out["train"]) if i not in val_idx]
                out["val"] = [s for i, s in enumerate(out["train"]) if i in val_idx]
                out["train"] = new_train
            if not out["test"] and len(out["train"]) >= 5:
                rng = np.random.default_rng(seed + 1)
                perm = rng.permutation(len(out["train"]))
                n_test = max(1, min(max_test, len(out["train"]) // 5))
                test_idx = set(perm[:n_test].tolist())
                new_train = [s for i, s in enumerate(out["train"]) if i not in test_idx]
                out["test"] = [s for i, s in enumerate(out["train"]) if i in test_idx]
                out["train"] = new_train
            return out

        # Fallback: split by whole example patch (event proxy), NEVER by random pixels.
        all_files = train_files + val_files + test_files
        pool = self._load_split_files(all_files, "all", max_train + max_val + max_test)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(pool))
        n_total = len(pool)
        n_tr = max(1, int(0.6 * n_total))
        n_va = max(1, int(0.2 * n_total))
        return {
            "train": [pool[i] for i in perm[:n_tr]],
            "val": [pool[i] for i in perm[n_tr : n_tr + n_va]],
            "test": [pool[i] for i in perm[n_tr + n_va :]],
        }


class OrganizerDatasetLoader(BaseWildfireDatasetLoader):
    """Placeholder hook for the official Ooty Hacks organizer dataset.

    To integrate later:
      1. Confirm organizer file formats, CRS, resolution, units, and splits.
      2. Implement `inspect()` and `load_splits()` returning `FireSample` items
         with `prev_fire_mask`, `target_mask`, and feature layers (excluding target).
      3. Register in `get_loader(source="organizer")` below.
    """

    source_name = "organizer_dataset_stub"

    def __init__(self, data_dir: Path | str = DEFAULT_RAW_DIR) -> None:
        self.data_dir = Path(data_dir)

    def inspect(self) -> DatasetInspection:
        return DatasetInspection(
            data_dir=str(self.data_dir),
            found=False,
            source_name=self.source_name,
            notes=[
                "Organizer dataset loader is a stub ready to be implemented once official data is provided.",
            ],
        )

    def load_splits(
        self,
        max_train: int = 200,
        max_val: int = 60,
        max_test: int = 100,
        seed: int = 42,
    ) -> dict[str, list[FireSample]]:
        raise NotImplementedError(
            "OrganizerDatasetLoader is not yet implemented. Add organizer schema parsing "
            "after receiving the official dataset specification."
        )


def get_loader(source: str = "kaggle", data_dir: Path | str = DEFAULT_RAW_DIR) -> BaseWildfireDatasetLoader:
    """Factory returning the requested dataset loader."""
    if source == "kaggle":
        return KaggleNextDayWildfireLoader(data_dir=data_dir)
    if source == "organizer":
        return OrganizerDatasetLoader(data_dir=data_dir)
    raise ValueError(f"Unknown dataset source '{source}'. Expected 'kaggle' or 'organizer'.")
