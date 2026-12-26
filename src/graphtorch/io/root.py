"""Schema-normalized ROOT reader and compact node-only tensor store.

Each entry in a TORCH input ROOT tree represents one optically isolated module
within a collision event. Rather than pre-materializing dense O(N_tracks * N_hits)
edges on disk, `ModuleStore` stores all track and hit observations contiguously in
CSR-style flat tensors with O(1) zero-copy slicing per module.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import torch
import uproot

SCHEMA_VERSION = 1

# Canonical column ordering for contiguous float32 feature arrays.
# Always reference these named tuples/indices instead of hardcoded integers.
TRACK_FLOAT_COLUMNS: tuple[str, ...] = (
    "xCoor",
    "yCoor",
    "xDir",
    "yDir",
    "zDir",
    "momentum",
    "pathlength",
    "t0",
)
TRACK_COL_INDEX: dict[str, int] = {name: i for i, name in enumerate(TRACK_FLOAT_COLUMNS)}

HIT_FLOAT_COLUMNS: tuple[str, ...] = (
    "hitX",
    "hitY",
    "hitT",
    "hitLocX",
    "hitLocY",
)
HIT_COL_INDEX: dict[str, int] = {name: i for i, name in enumerate(HIT_FLOAT_COLUMNS)}

# Canonical branch name -> accepted aliases across ROOT tuple versions.
BRANCH_ALIASES: dict[str, tuple[str, ...]] = {
    "runNumber": ("runNumber",),
    "eventNumber": ("eventNumber",),
    "module": ("module", "moduleID", "moduleId"),
    "trackId": ("trackId", "trackID"),
    "pid": ("pid", "trackPid", "trackPID"),
    "xCoor": ("xCoor",),
    "yCoor": ("yCoor",),
    "xDir": ("xDir",),
    "yDir": ("yDir",),
    "zDir": ("zDir",),
    "momentum": ("momentum",),
    "pathlength": ("pathlength",),
    "t0": ("t0",),
    "hitX": ("hitX",),
    "hitY": ("hitY",),
    "hitT": ("hitT",),
    "hitLocX": ("hitLocX",),
    "hitLocY": ("hitLocY",),
    "hitTrackId": ("hitTrackId", "hitTrackID"),
    "hitIsDownward": ("hitIsDownward",),
}

REQUIRED_CANONICAL_BRANCHES: tuple[str, ...] = (
    "runNumber",
    "eventNumber",
    "module",
    "trackId",
    "pid",
    *TRACK_FLOAT_COLUMNS,
    *HIT_FLOAT_COLUMNS,
    "hitTrackId",
    "hitIsDownward",
)


def resolve_branch_mapping(
    available_branches: Sequence[str],
    required: Sequence[str] = REQUIRED_CANONICAL_BRANCHES,
    aliases: Mapping[str, tuple[str, ...]] = BRANCH_ALIASES,
) -> dict[str, str]:
    """Map canonical branch names to the concrete branch names present in a ROOT tree."""
    available_set = set(available_branches)
    resolved: dict[str, str] = {}
    missing: list[str] = []

    for canonical in required:
        candidates = aliases.get(canonical, (canonical,))
        match = next((name for name in candidates if name in available_set), None)
        if match is None:
            missing.append(f"{canonical} (tried {candidates})")
        else:
            resolved[canonical] = match

    if missing:
        raise ValueError(
            "ROOT tree is missing required branches: " + ", ".join(missing)
        )
    return resolved


@dataclass(frozen=True)
class ModuleSlice:
    """Zero-copy view of a single TORCH module entry."""

    run_number: int
    event_number: int
    module_id: int
    track_features: torch.Tensor  # [N_tracks, len(TRACK_FLOAT_COLUMNS)] float32
    track_id: torch.Tensor  # [N_tracks] int32
    track_pid: torch.Tensor  # [N_tracks] int32
    hit_features: torch.Tensor  # [N_hits, len(HIT_FLOAT_COLUMNS)] float32
    hit_track_id: torch.Tensor  # [N_hits] int32
    hit_is_downward: torch.Tensor  # [N_hits] bool

    @property
    def num_tracks(self) -> int:
        return int(self.track_features.shape[0])

    @property
    def num_hits(self) -> int:
        return int(self.hit_features.shape[0])


@dataclass(frozen=True)
class ModuleStore:
    """Contiguous CSR-style tensor store for all module-events in a dataset."""

    run_number: torch.Tensor  # [M] int32
    event_number: torch.Tensor  # [M] int64
    module_id: torch.Tensor  # [M] int32
    track_offsets: torch.Tensor  # [M + 1] int64
    hit_offsets: torch.Tensor  # [M + 1] int64
    track_features: torch.Tensor  # [total_tracks, 8] float32
    track_id: torch.Tensor  # [total_tracks] int32
    track_pid: torch.Tensor  # [total_tracks] int32
    hit_features: torch.Tensor  # [total_hits, 5] float32
    hit_track_id: torch.Tensor  # [total_hits] int32
    hit_is_downward: torch.Tensor  # [total_hits] bool
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        n_mod = int(self.event_number.shape[0])
        if self.track_offsets.shape != (n_mod + 1,):
            raise ValueError(
                f"track_offsets shape {tuple(self.track_offsets.shape)} != ({n_mod + 1},)"
            )
        if self.hit_offsets.shape != (n_mod + 1,):
            raise ValueError(
                f"hit_offsets shape {tuple(self.hit_offsets.shape)} != ({n_mod + 1},)"
            )
        if self.track_features.ndim != 2 or self.track_features.shape[1] != len(
            TRACK_FLOAT_COLUMNS
        ):
            raise ValueError(
                f"Expected track_features width {len(TRACK_FLOAT_COLUMNS)}, "
                f"got {tuple(self.track_features.shape)}"
            )
        if self.hit_features.ndim != 2 or self.hit_features.shape[1] != len(
            HIT_FLOAT_COLUMNS
        ):
            raise ValueError(
                f"Expected hit_features width {len(HIT_FLOAT_COLUMNS)}, "
                f"got {tuple(self.hit_features.shape)}"
            )
        total_tracks = int(self.track_offsets[-1].item())
        total_hits = int(self.hit_offsets[-1].item())
        if self.track_features.shape[0] != total_tracks:
            raise ValueError(
                f"track_features length {self.track_features.shape[0]} != "
                f"track_offsets[-1] {total_tracks}"
            )
        if self.hit_features.shape[0] != total_hits:
            raise ValueError(
                f"hit_features length {self.hit_features.shape[0]} != "
                f"hit_offsets[-1] {total_hits}"
            )

    def __len__(self) -> int:
        return int(self.event_number.shape[0])

    @property
    def total_tracks(self) -> int:
        return int(self.track_features.shape[0])

    @property
    def total_hits(self) -> int:
        return int(self.hit_features.shape[0])

    def get_module(self, idx: int) -> ModuleSlice:
        """Return a zero-copy `ModuleSlice` for module index `idx`."""
        n_mod = len(self)
        if idx < 0:
            idx += n_mod
        if not 0 <= idx < n_mod:
            raise IndexError(f"Module index {idx} out of range for store of size {n_mod}")

        t0 = int(self.track_offsets[idx].item())
        t1 = int(self.track_offsets[idx + 1].item())
        h0 = int(self.hit_offsets[idx].item())
        h1 = int(self.hit_offsets[idx + 1].item())

        return ModuleSlice(
            run_number=int(self.run_number[idx].item()),
            event_number=int(self.event_number[idx].item()),
            module_id=int(self.module_id[idx].item()),
            track_features=self.track_features[t0:t1],
            track_id=self.track_id[t0:t1],
            track_pid=self.track_pid[t0:t1],
            hit_features=self.hit_features[h0:h1],
            hit_track_id=self.hit_track_id[h0:h1],
            hit_is_downward=self.hit_is_downward[h0:h1],
        )

    def save(self, path: str | Path) -> Path:
        """Persist as a safe tensor-only `.pt` file compatible with `weights_only=True`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": torch.tensor(self.schema_version, dtype=torch.int64),
            "run_number": self.run_number,
            "event_number": self.event_number,
            "module_id": self.module_id,
            "track_offsets": self.track_offsets,
            "hit_offsets": self.hit_offsets,
            "track_features": self.track_features,
            "track_id": self.track_id,
            "track_pid": self.track_pid,
            "hit_features": self.hit_features,
            "hit_track_id": self.hit_track_id,
            "hit_is_downward": self.hit_is_downward,
        }
        tmp_path = out.with_suffix(out.suffix + ".tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> ModuleStore:
        """Load a `ModuleStore` safely with `weights_only=True`."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        version = int(payload["schema_version"].item())
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible ModuleStore schema_version={version} "
                f"(expected {SCHEMA_VERSION}). Rebuild the cache."
            )
        return cls(
            run_number=payload["run_number"],
            event_number=payload["event_number"],
            module_id=payload["module_id"],
            track_offsets=payload["track_offsets"],
            hit_offsets=payload["hit_offsets"],
            track_features=payload["track_features"],
            track_id=payload["track_id"],
            track_pid=payload["track_pid"],
            hit_features=payload["hit_features"],
            hit_track_id=payload["hit_track_id"],
            hit_is_downward=payload["hit_is_downward"],
            schema_version=version,
        )


def _flatten_ak_1d(arr: ak.Array, dtype: np.dtype[Any]) -> np.ndarray:
    """Flatten a 2D ragged Awkward array to a contiguous 1D NumPy array."""
    flat = ak.to_numpy(ak.flatten(arr, axis=1))
    return np.asarray(flat, dtype=dtype)


def _to_int32_ids(arr: ak.Array, branch_name: str) -> np.ndarray:
    """Convert an integer or integer-valued float branch (e.g. hitTrackId) to int32."""
    raw = ak.to_numpy(ak.flatten(arr, axis=1))
    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"Non-finite values found in branch '{branch_name}'")
        rounded = np.rint(raw)
        if raw.size > 0 and float(np.max(np.abs(raw - rounded))) > 1e-4:
            raise ValueError(
                f"Branch '{branch_name}' contains non-integer float values"
            )
        return rounded.astype(np.int32)
    return np.asarray(raw, dtype=np.int32)


def read_root_to_module_store(
    root_file: str | Path,
    tree_name: str = "events",
    *,
    max_entries: int | None = None,
    min_tracks: int = 1,
    min_hits: int = 1,
    step_size: str | int = "250 MB",
    strict_finite: bool = True,
) -> ModuleStore:
    """Read a TORCH ROOT file into a schema-normalized, contiguous `ModuleStore`."""
    root_path = Path(root_file)
    if not root_path.exists():
        raise FileNotFoundError(f"ROOT file not found: {root_path}")

    run_chunks: list[np.ndarray] = []
    event_chunks: list[np.ndarray] = []
    module_chunks: list[np.ndarray] = []
    n_tracks_chunks: list[np.ndarray] = []
    n_hits_chunks: list[np.ndarray] = []
    track_feat_chunks: list[np.ndarray] = []
    track_id_chunks: list[np.ndarray] = []
    track_pid_chunks: list[np.ndarray] = []
    hit_feat_chunks: list[np.ndarray] = []
    hit_track_id_chunks: list[np.ndarray] = []
    hit_downward_chunks: list[np.ndarray] = []

    with uproot.open(root_path) as file:
        if tree_name not in file:
            available = list(file.keys())
            raise KeyError(
                f"Tree '{tree_name}' not found in {root_path}. Available keys: {available}"
            )
        tree = file[tree_name]
        branch_map = resolve_branch_mapping(list(tree.keys()))
        read_branches = list(dict.fromkeys(branch_map.values()))

        for batch in tree.iterate(
            read_branches,
            entry_stop=max_entries,
            step_size=step_size,
            library="ak",
        ):
            n_tracks = ak.to_numpy(ak.num(batch[branch_map["trackId"]], axis=1)).astype(
                np.int64
            )
            n_hits = ak.to_numpy(ak.num(batch[branch_map["hitTrackId"]], axis=1)).astype(
                np.int64
            )
            keep_mask = (n_tracks >= min_tracks) & (n_hits >= min_hits)
            if not np.any(keep_mask):
                continue

            if not np.all(keep_mask):
                batch = batch[keep_mask]
                n_tracks = n_tracks[keep_mask]
                n_hits = n_hits[keep_mask]

            run_chunks.append(
                np.asarray(ak.to_numpy(batch[branch_map["runNumber"]]), dtype=np.int32)
            )
            event_chunks.append(
                np.asarray(ak.to_numpy(batch[branch_map["eventNumber"]]), dtype=np.int64)
            )
            module_chunks.append(
                np.asarray(ak.to_numpy(batch[branch_map["module"]]), dtype=np.int32)
            )
            n_tracks_chunks.append(n_tracks)
            n_hits_chunks.append(n_hits)

            track_cols = [
                _flatten_ak_1d(batch[branch_map[col]], np.dtype(np.float32))
                for col in TRACK_FLOAT_COLUMNS
            ]
            track_feat = np.stack(track_cols, axis=1)
            if strict_finite and not np.all(np.isfinite(track_feat)):
                raise ValueError(f"Non-finite track features found in {root_path}")

            hit_cols = [
                _flatten_ak_1d(batch[branch_map[col]], np.dtype(np.float32))
                for col in HIT_FLOAT_COLUMNS
            ]
            hit_feat = np.stack(hit_cols, axis=1)
            if strict_finite and not np.all(np.isfinite(hit_feat)):
                raise ValueError(f"Non-finite hit features found in {root_path}")

            track_feat_chunks.append(track_feat)
            track_id_chunks.append(
                _to_int32_ids(batch[branch_map["trackId"]], branch_map["trackId"])
            )
            track_pid_chunks.append(
                _to_int32_ids(batch[branch_map["pid"]], branch_map["pid"])
            )
            hit_feat_chunks.append(hit_feat)
            hit_track_id_chunks.append(
                _to_int32_ids(batch[branch_map["hitTrackId"]], branch_map["hitTrackId"])
            )
            hit_downward_chunks.append(
                _flatten_ak_1d(batch[branch_map["hitIsDownward"]], np.dtype(np.bool_))
            )

    if not event_chunks:
        return ModuleStore(
            run_number=torch.empty(0, dtype=torch.int32),
            event_number=torch.empty(0, dtype=torch.int64),
            module_id=torch.empty(0, dtype=torch.int32),
            track_offsets=torch.zeros(1, dtype=torch.int64),
            hit_offsets=torch.zeros(1, dtype=torch.int64),
            track_features=torch.empty((0, len(TRACK_FLOAT_COLUMNS)), dtype=torch.float32),
            track_id=torch.empty(0, dtype=torch.int32),
            track_pid=torch.empty(0, dtype=torch.int32),
            hit_features=torch.empty((0, len(HIT_FLOAT_COLUMNS)), dtype=torch.float32),
            hit_track_id=torch.empty(0, dtype=torch.int32),
            hit_is_downward=torch.empty(0, dtype=torch.bool),
        )

    n_tracks_all = np.concatenate(n_tracks_chunks)
    n_hits_all = np.concatenate(n_hits_chunks)
    track_offsets = np.empty(len(n_tracks_all) + 1, dtype=np.int64)
    track_offsets[0] = 0
    np.cumsum(n_tracks_all, out=track_offsets[1:])

    hit_offsets = np.empty(len(n_hits_all) + 1, dtype=np.int64)
    hit_offsets[0] = 0
    np.cumsum(n_hits_all, out=hit_offsets[1:])

    return ModuleStore(
        run_number=torch.from_numpy(np.concatenate(run_chunks)),
        event_number=torch.from_numpy(np.concatenate(event_chunks)),
        module_id=torch.from_numpy(np.concatenate(module_chunks)),
        track_offsets=torch.from_numpy(track_offsets),
        hit_offsets=torch.from_numpy(hit_offsets),
        track_features=torch.from_numpy(np.concatenate(track_feat_chunks, axis=0)),
        track_id=torch.from_numpy(np.concatenate(track_id_chunks)),
        track_pid=torch.from_numpy(np.concatenate(track_pid_chunks)),
        hit_features=torch.from_numpy(np.concatenate(hit_feat_chunks, axis=0)),
        hit_track_id=torch.from_numpy(np.concatenate(hit_track_id_chunks)),
        hit_is_downward=torch.from_numpy(np.concatenate(hit_downward_chunks)),
    )


def cache_key_for_root(
    root_file: str | Path,
    tree_name: str = "events",
    *,
    max_entries: int | None = None,
    min_tracks: int = 1,
    min_hits: int = 1,
) -> str:
    """Compute a deterministic cache key that invalidates when source or options change."""
    root_path = Path(root_file).resolve()
    stat = root_path.stat()
    spec = (
        f"schema={SCHEMA_VERSION}|name={root_path.name}|size={stat.st_size}|"
        f"mtime_ns={stat.st_mtime_ns}|tree={tree_name}|"
        f"max_entries={max_entries}|min_tracks={min_tracks}|min_hits={min_hits}"
    )
    digest = hashlib.sha256(spec.encode("utf-8")).hexdigest()[:16]
    return f"{root_path.stem}_v{SCHEMA_VERSION}_{digest}.pt"


def load_or_build_module_store(
    root_file: str | Path,
    cache_dir: str | Path,
    tree_name: str = "events",
    *,
    max_entries: int | None = None,
    min_tracks: int = 1,
    min_hits: int = 1,
    force_rebuild: bool = False,
) -> tuple[ModuleStore, Path]:
    """Load a cached `ModuleStore` or build and persist it on cache miss."""
    cache_path = Path(cache_dir) / cache_key_for_root(
        root_file,
        tree_name=tree_name,
        max_entries=max_entries,
        min_tracks=min_tracks,
        min_hits=min_hits,
    )
    if cache_path.exists() and not force_rebuild:
        return ModuleStore.load(cache_path), cache_path

    store = read_root_to_module_store(
        root_file,
        tree_name=tree_name,
        max_entries=max_entries,
        min_tracks=min_tracks,
        min_hits=min_hits,
    )
    store.save(cache_path)
    return store, cache_path
