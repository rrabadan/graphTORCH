"""Event-grouped splits, PyTorch Dataset wrapper, and padded dense collation.

Key design choices:
- Splits are grouped strictly by `(run_number, event_number)` so optically isolated
  modules from the same collision event never straddle train and validation.
- Per-hit assignment targets use `BKG_CLASS_INDEX = 0` for background/unmatched
  hits and `1..N_tracks` for matched tracks (`t + 1`), with `IGNORE_INDEX = -100`
  on padded hit positions. Putting background at index 0 keeps targets invariant
  to each batch's padded `T_max`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from graphtorch.io.root import HIT_FLOAT_COLUMNS, TRACK_FLOAT_COLUMNS, ModuleSlice, ModuleStore

BKG_CLASS_INDEX: int = 0
IGNORE_INDEX: int = -100


def event_grouped_split(
    store: ModuleStore,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split module indices into train/val grouped by `(run, event)`."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(store) == 0:
        raise ValueError("Cannot split an empty ModuleStore")

    run_np = store.run_number.numpy().astype(np.int64, copy=False)
    ev_np = store.event_number.numpy().astype(np.int64, copy=False)
    keys = np.stack([run_np, ev_np], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    n_events = int(inverse.max()) + 1
    if n_events < 2:
        raise ValueError(
            f"Need at least 2 unique (run, event) groups to split, found {n_events}"
        )

    n_val_events = max(1, min(n_events - 1, int(round(val_fraction * n_events))))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_events)
    val_event_ids = perm[:n_val_events]

    is_val = np.isin(inverse, val_event_ids)
    train_indices = np.flatnonzero(~is_val).astype(np.int64)
    val_indices = np.flatnonzero(is_val).astype(np.int64)
    return train_indices, val_indices


def compute_hit_targets(
    track_id: torch.Tensor,
    hit_track_id: torch.Tensor,
    *,
    on_ambiguous: Literal["ignore", "raise"] = "ignore",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-hit dustbin targets `[H]` and boolean edge targets `[T, H]`.

    Args:
        track_id: 1D tensor `[T]` of reconstructed track MC truth IDs.
        hit_track_id: 1D tensor `[H]` of hit MC truth track IDs.
        on_ambiguous: Policy when clone tracks share the same `track_id` and both
            match a hit (`~0.003%` of real LHCb modules). `"ignore"` assigns
            `IGNORE_INDEX` (`-100`) so cross-entropy does not force an arbitrary
            clone choice; `"raise"` throws `ValueError`.

    Returns:
        hit_target: int64 tensor of shape `[H]`, where `0` = background/unmatched
            hit, `t + 1` = matched to track `t` (`0 <= t < T`), and `-100` = ignored.
        edge_target: bool tensor of shape `[T, H]`, `True` iff `track_id[t] == hit_track_id[h]`.
    """
    if track_id.ndim != 1 or hit_track_id.ndim != 1:
        raise ValueError("track_id and hit_track_id must be 1D tensors")

    edge_target = track_id[:, None] == hit_track_id[None, :]  # [T, H]
    matches_per_hit = edge_target.sum(dim=0)
    is_ambiguous = matches_per_hit > 1
    if torch.any(is_ambiguous) and on_ambiguous == "raise":
        raise ValueError("Duplicate track_id matched the same hit within a single module")

    has_unique_match = matches_per_hit == 1
    matched_track_idx = edge_target.to(torch.int64).argmax(dim=0)  # [H]
    hit_target = torch.where(
        has_unique_match,
        matched_track_idx + 1,
        torch.full_like(matched_track_idx, BKG_CLASS_INDEX),
    )
    if torch.any(is_ambiguous):
        hit_target = torch.where(
            is_ambiguous,
            torch.full_like(hit_target, IGNORE_INDEX),
            hit_target,
        )
    return hit_target, edge_target


@dataclass(frozen=True)
class ModuleSample:
    """Single module item returned by `TorchModuleDataset.__getitem__`."""

    module: ModuleSlice
    hit_target: torch.Tensor  # [H] int64 (0=bkg, 1..T=track)
    edge_target: torch.Tensor  # [T, H] bool


@dataclass(frozen=True)
class ModuleBatch:
    """Padded dense batch of TORCH modules for pure-PyTorch attention/GNN models."""

    track_features: torch.Tensor  # [B, T, 8] float32
    hit_features: torch.Tensor  # [B, H, 5] float32
    track_mask: torch.Tensor  # [B, T] bool (True = valid track)
    hit_mask: torch.Tensor  # [B, H] bool (True = valid hit)
    hit_target: torch.Tensor  # [B, H] int64 (0=bkg, 1..T=track, -100=pad)
    edge_target: torch.Tensor  # [B, T, H] bool (False on pads)
    track_pid: torch.Tensor  # [B, T] int32 (0 on pads)
    hit_is_downward: torch.Tensor  # [B, H] bool (False on pads)
    n_tracks: torch.Tensor  # [B] int32
    n_hits: torch.Tensor  # [B] int32
    event_number: torch.Tensor  # [B] int64
    module_id: torch.Tensor  # [B] int32

    @property
    def batch_size(self) -> int:
        return int(self.track_features.shape[0])

    @property
    def max_tracks(self) -> int:
        return int(self.track_features.shape[1])

    @property
    def max_hits(self) -> int:
        return int(self.hit_features.shape[1])

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> ModuleBatch:
        """Move all batch tensors to `device`."""
        return ModuleBatch(
            track_features=self.track_features.to(device, non_blocking=non_blocking),
            hit_features=self.hit_features.to(device, non_blocking=non_blocking),
            track_mask=self.track_mask.to(device, non_blocking=non_blocking),
            hit_mask=self.hit_mask.to(device, non_blocking=non_blocking),
            hit_target=self.hit_target.to(device, non_blocking=non_blocking),
            edge_target=self.edge_target.to(device, non_blocking=non_blocking),
            track_pid=self.track_pid.to(device, non_blocking=non_blocking),
            hit_is_downward=self.hit_is_downward.to(device, non_blocking=non_blocking),
            n_tracks=self.n_tracks.to(device, non_blocking=non_blocking),
            n_hits=self.n_hits.to(device, non_blocking=non_blocking),
            event_number=self.event_number.to(device, non_blocking=non_blocking),
            module_id=self.module_id.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> ModuleBatch:
        """Pin host memory for asynchronous H2D copies in PyTorch DataLoader."""
        return ModuleBatch(
            track_features=self.track_features.pin_memory(),
            hit_features=self.hit_features.pin_memory(),
            track_mask=self.track_mask.pin_memory(),
            hit_mask=self.hit_mask.pin_memory(),
            hit_target=self.hit_target.pin_memory(),
            edge_target=self.edge_target.pin_memory(),
            track_pid=self.track_pid.pin_memory(),
            hit_is_downward=self.hit_is_downward.pin_memory(),
            n_tracks=self.n_tracks.pin_memory(),
            n_hits=self.n_hits.pin_memory(),
            event_number=self.event_number.pin_memory(),
            module_id=self.module_id.pin_memory(),
        )


class TorchModuleDataset(Dataset[ModuleSample]):
    """PyTorch Dataset backed by a `ModuleStore` and an optional index subset."""

    def __init__(
        self,
        store: ModuleStore,
        indices: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        self.store = store
        if indices is None:
            self.indices = np.arange(len(store), dtype=np.int64)
        else:
            idx_arr = np.asarray(indices, dtype=np.int64)
            if idx_arr.ndim != 1:
                raise ValueError(f"indices must be 1D, got shape {idx_arr.shape}")
            if idx_arr.size > 0 and (idx_arr.min() < 0 or idx_arr.max() >= len(store)):
                raise IndexError(
                    f"indices out of bounds for ModuleStore of size {len(store)}"
                )
            self.indices = idx_arr

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, idx: int) -> ModuleSample:
        mod_idx = int(self.indices[idx])
        mod = self.store.get_module(mod_idx)
        hit_target, edge_target = compute_hit_targets(mod.track_id, mod.hit_track_id)
        return ModuleSample(module=mod, hit_target=hit_target, edge_target=edge_target)

    def module_lengths(self) -> np.ndarray:
        """Return the number of hits per item in this dataset (aligned with dataset indices)."""
        h_offsets = self.store.hit_offsets.numpy()
        return (h_offsets[self.indices + 1] - h_offsets[self.indices]).astype(np.int64)


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Groups modules of similar hit count into batches to minimize dense padding waste.

    When `shuffle=True`, items are first grouped into mega-batches of
    `bucket_multiplier * batch_size` random items, sorted by length within each
    mega-batch, sliced into batches, and the resulting batch order is shuffled.
    This preserves SGD stochasticity while raising hit fill ratio from ~33% to >85%.
    """

    def __init__(
        self,
        lengths: Sequence[int] | np.ndarray,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        bucket_multiplier: int = 16,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if bucket_multiplier <= 0:
            raise ValueError(f"bucket_multiplier must be > 0, got {bucket_multiplier}")
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.bucket_multiplier = bucket_multiplier
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        n = int(self.lengths.shape[0])
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        n = int(self.lengths.shape[0])
        if n == 0:
            return iter(())

        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable")
            batches = [
                order[i : i + self.batch_size].tolist()
                for i in range(0, n, self.batch_size)
                if not self.drop_last or i + self.batch_size <= n
            ]
            return iter(batches)

        rng = np.random.default_rng(self.seed + self._epoch)
        perm = rng.permutation(n)
        mega_size = self.bucket_multiplier * self.batch_size
        batches: list[list[int]] = []
        for start in range(0, n, mega_size):
            chunk = perm[start : start + mega_size]
            chunk_sorted = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            for i in range(0, len(chunk_sorted), self.batch_size):
                batch = chunk_sorted[i : i + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch.tolist())

        batch_order = rng.permutation(len(batches))
        return iter([batches[int(i)] for i in batch_order])


def collate_modules(samples: Sequence[ModuleSample]) -> ModuleBatch:
    """Collate variable-size `ModuleSample` items into a padded dense `ModuleBatch`."""
    if not samples:
        raise ValueError("Cannot collate an empty batch of ModuleSample")

    bsz = len(samples)
    max_t = max(s.module.num_tracks for s in samples)
    max_h = max(s.module.num_hits for s in samples)

    track_features = torch.zeros((bsz, max_t, len(TRACK_FLOAT_COLUMNS)), dtype=torch.float32)
    hit_features = torch.zeros((bsz, max_h, len(HIT_FLOAT_COLUMNS)), dtype=torch.float32)
    track_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    hit_mask = torch.zeros((bsz, max_h), dtype=torch.bool)
    hit_target = torch.full((bsz, max_h), IGNORE_INDEX, dtype=torch.int64)
    edge_target = torch.zeros((bsz, max_t, max_h), dtype=torch.bool)
    track_pid = torch.zeros((bsz, max_t), dtype=torch.int32)
    hit_is_downward = torch.zeros((bsz, max_h), dtype=torch.bool)
    n_tracks = torch.empty(bsz, dtype=torch.int32)
    n_hits = torch.empty(bsz, dtype=torch.int32)
    event_number = torch.empty(bsz, dtype=torch.int64)
    module_id = torch.empty(bsz, dtype=torch.int32)

    for b, sample in enumerate(samples):
        mod = sample.module
        nt = mod.num_tracks
        nh = mod.num_hits

        track_features[b, :nt] = mod.track_features
        hit_features[b, :nh] = mod.hit_features
        track_mask[b, :nt] = True
        hit_mask[b, :nh] = True
        hit_target[b, :nh] = sample.hit_target
        edge_target[b, :nt, :nh] = sample.edge_target
        track_pid[b, :nt] = mod.track_pid
        hit_is_downward[b, :nh] = mod.hit_is_downward
        n_tracks[b] = nt
        n_hits[b] = nh
        event_number[b] = mod.event_number
        module_id[b] = mod.module_id

    return ModuleBatch(
        track_features=track_features,
        hit_features=hit_features,
        track_mask=track_mask,
        hit_mask=hit_mask,
        hit_target=hit_target,
        edge_target=edge_target,
        track_pid=track_pid,
        hit_is_downward=hit_is_downward,
        n_tracks=n_tracks,
        n_hits=n_hits,
        event_number=event_number,
        module_id=module_id,
    )
