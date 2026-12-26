from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from graphtorch.io import (
    BKG_CLASS_INDEX,
    HIT_FLOAT_COLUMNS,
    IGNORE_INDEX,
    TRACK_FLOAT_COLUMNS,
    LengthBucketBatchSampler,
    ModuleStore,
    TorchModuleDataset,
    collate_modules,
    event_grouped_split,
    read_root_to_module_store,
)
from graphtorch.io.dataset import compute_hit_targets


def _make_synthetic_store(
    events: list[tuple[int, int, int, list[int], list[int]]],
) -> ModuleStore:
    """Build a synthetic ModuleStore from `(run, event, module, track_ids, hit_track_ids)`."""
    rng = np.random.default_rng(123)
    run_nums = torch.tensor([e[0] for e in events], dtype=torch.int32)
    ev_nums = torch.tensor([e[1] for e in events], dtype=torch.int64)
    mod_ids = torch.tensor([e[2] for e in events], dtype=torch.int32)

    t_counts = [len(e[3]) for e in events]
    h_counts = [len(e[4]) for e in events]
    t_offsets = torch.tensor([0, *np.cumsum(t_counts).tolist()], dtype=torch.int64)
    h_offsets = torch.tensor([0, *np.cumsum(h_counts).tolist()], dtype=torch.int64)

    total_t = sum(t_counts)
    total_h = sum(h_counts)
    track_features = torch.from_numpy(
        rng.normal(size=(total_t, len(TRACK_FLOAT_COLUMNS))).astype(np.float32)
    )
    hit_features = torch.from_numpy(
        rng.normal(size=(total_h, len(HIT_FLOAT_COLUMNS))).astype(np.float32)
    )
    track_id = torch.tensor([tid for e in events for tid in e[3]], dtype=torch.int32)
    track_pid = torch.tensor(
        [211 if i % 2 == 0 else 2212 for i in range(total_t)], dtype=torch.int32
    )
    hit_track_id = torch.tensor([hid for e in events for hid in e[4]], dtype=torch.int32)
    hit_is_downward = torch.tensor([i % 3 == 0 for i in range(total_h)], dtype=torch.bool)

    return ModuleStore(
        run_number=run_nums,
        event_number=ev_nums,
        module_id=mod_ids,
        track_offsets=t_offsets,
        hit_offsets=h_offsets,
        track_features=track_features,
        track_id=track_id,
        track_pid=track_pid,
        hit_features=hit_features,
        hit_track_id=hit_track_id,
        hit_is_downward=hit_is_downward,
    )


def test_event_grouped_split_zero_leakage_and_multirun() -> None:
    # 10 events across 2 runs, with 3 modules per event (30 modules total).
    # Run 1 and Run 2 share event numbers 0..4 to verify grouping keys on (run, event).
    entries = []
    for run in (1, 2):
        for ev in range(5):
            for mod in range(3):
                entries.append((run, ev, mod, [10, 20], [10, 99, 20]))
    store = _make_synthetic_store(entries)

    train_idx, val_idx = event_grouped_split(store, val_fraction=0.2, seed=42)
    assert len(train_idx) + len(val_idx) == len(store)
    assert set(train_idx.tolist()).isdisjoint(set(val_idx.tolist()))

    train_keys = {
        (int(store.run_number[i]), int(store.event_number[i])) for i in train_idx
    }
    val_keys = {
        (int(store.run_number[i]), int(store.event_number[i])) for i in val_idx
    }
    assert train_keys.isdisjoint(val_keys)
    assert len(val_keys) == 2  # 20% of 10 unique (run, event) keys
    assert len(train_keys) == 8

    # Deterministic given the same seed.
    train_idx2, val_idx2 = event_grouped_split(store, val_fraction=0.2, seed=42)
    assert np.array_equal(train_idx, train_idx2)
    assert np.array_equal(val_idx, val_idx2)


def test_event_grouped_split_requires_multiple_events() -> None:
    store = _make_synthetic_store(
        [(1, 100, 1, [1], [1, 2]), (1, 100, 2, [3], [3, 4])]
    )
    with pytest.raises(ValueError, match="at least 2 unique"):
        event_grouped_split(store, val_fraction=0.2, seed=0)


def test_compute_hit_targets_mapping_and_duplicate_guard() -> None:
    track_id = torch.tensor([10, 20, 30], dtype=torch.int32)
    hit_track_id = torch.tensor([99, 20, 10, 88, 30, 10], dtype=torch.int32)

    hit_target, edge_target = compute_hit_targets(track_id, hit_track_id)
    assert hit_target.tolist() == [BKG_CLASS_INDEX, 2, 1, BKG_CLASS_INDEX, 3, 1]
    assert edge_target.shape == (3, 6)
    assert edge_target[0].tolist() == [False, False, True, False, False, True]
    assert edge_target[1].tolist() == [False, True, False, False, False, False]
    assert edge_target[2].tolist() == [False, False, False, False, True, False]

    # Clone tracks (duplicate track_id matching the same hit):
    # default policy marks ambiguous hits as IGNORE_INDEX while preserving edge_target.
    clone_tids = torch.tensor([10, 10, 20], dtype=torch.int32)
    clone_hids = torch.tensor([10, 20, 99], dtype=torch.int32)
    amb_target, amb_edge = compute_hit_targets(clone_tids, clone_hids)
    assert amb_target.tolist() == [IGNORE_INDEX, 3, BKG_CLASS_INDEX]
    assert amb_edge[:, 0].tolist() == [True, True, False]

    with pytest.raises(ValueError, match="Duplicate track_id"):
        compute_hit_targets(clone_tids, clone_hids, on_ambiguous="raise")


def test_padded_collate_and_cross_entropy_compatibility() -> None:
    store = _make_synthetic_store(
        [
            (1, 1, 1, [10], [10, 99]),  # 1 track, 2 hits
            (1, 2, 2, [10, 20, 30], [30, 99, 10, 88, 20]),  # 3 tracks, 5 hits
            (1, 3, 3, [5, 6], [99, 98, 97]),  # 2 tracks, 3 hits (all background)
        ]
    )
    ds = TorchModuleDataset(store)
    loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=collate_modules)
    batch = next(iter(loader))

    assert batch.batch_size == 3
    assert batch.max_tracks == 3
    assert batch.max_hits == 5
    assert batch.track_features.shape == (3, 3, len(TRACK_FLOAT_COLUMNS))
    assert batch.hit_features.shape == (3, 5, len(HIT_FLOAT_COLUMNS))
    assert batch.n_tracks.tolist() == [1, 3, 2]
    assert batch.n_hits.tolist() == [2, 5, 3]

    # Padding invariants
    assert batch.track_mask[0].tolist() == [True, False, False]
    assert batch.hit_mask[0].tolist() == [True, True, False, False, False]
    assert batch.hit_target[0].tolist() == [1, 0, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX]
    assert batch.hit_target[1].tolist() == [3, 0, 1, 0, 2]
    assert batch.hit_target[2].tolist() == [0, 0, 0, IGNORE_INDEX, IGNORE_INDEX]
    assert not batch.edge_target[0, 1:].any()
    assert not batch.edge_target[0, :, 2:].any()
    assert batch.track_pid[0, 1:].tolist() == [0, 0]
    assert not batch.hit_is_downward[0, 2:].any()

    # Cross-entropy compatibility with [B, H, 1 + T] dustbin logits (index 0 = bkg).
    logits = torch.zeros((batch.batch_size, batch.max_hits, 1 + batch.max_tracks))
    # Mask invalid track slots (indices 1..T) with -inf.
    invalid_track = ~batch.track_mask[:, None, :]  # [B, 1, T]
    logits[:, :, 1:] = logits[:, :, 1:].masked_fill(invalid_track, float("-inf"))

    loss = F.cross_entropy(logits.transpose(1, 2), batch.hit_target, ignore_index=IGNORE_INDEX)
    assert torch.isfinite(loss)
    # With uniform 0 logits over (1 + n_tracks) valid classes per hit,
    # cross-entropy equals the mean of log(1 + n_t).
    expected_terms = [np.log(2)] * 2 + [np.log(4)] * 5 + [np.log(3)] * 3
    assert loss.item() == pytest.approx(float(np.mean(expected_terms)), rel=1e-5)

    # Device move round-trip
    moved = batch.to("cpu")
    assert torch.equal(moved.hit_target, batch.hit_target)


def test_length_bucket_batch_sampler_coverage_and_efficiency() -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(5, 500, size=205)

    sampler = LengthBucketBatchSampler(lengths, batch_size=16, shuffle=True, seed=7)
    batches_ep0 = list(sampler)
    assert len(batches_ep0) == len(sampler) == 13
    flat_ep0 = [idx for b in batches_ep0 for idx in b]
    assert sorted(flat_ep0) == list(range(205))

    # Epoch change produces different batch orderings while covering every item once.
    sampler.set_epoch(1)
    batches_ep1 = list(sampler)
    assert batches_ep1 != batches_ep0
    assert sorted(idx for b in batches_ep1 for idx in b) == list(range(205))

    # Bucketed padding fill ratio should strongly beat unbucketed random batching.
    bucket_padded = sum(len(b) * int(lengths[b].max()) for b in batches_ep0)
    bucket_fill = lengths.sum() / bucket_padded
    assert bucket_fill > 0.80

    # drop_last drops only the tail batch
    sampler_drop = LengthBucketBatchSampler(lengths, batch_size=16, shuffle=False, drop_last=True)
    batches_drop = list(sampler_drop)
    assert len(batches_drop) == len(sampler_drop) == 12
    assert all(len(b) == 16 for b in batches_drop)


@pytest.mark.data
def test_real_root_event_split_and_dataloader() -> None:
    path = Path("data/gnn-inputs-train.root")
    if not path.exists():
        pytest.skip("data/gnn-inputs-train.root not available")

    store = read_root_to_module_store(path, max_entries=2000)
    train_idx, val_idx = event_grouped_split(store, val_fraction=0.2, seed=42)

    train_events = set(store.event_number[train_idx].tolist())
    val_events = set(store.event_number[val_idx].tolist())
    assert train_events.isdisjoint(val_events)

    val_ds = TorchModuleDataset(store, val_idx)
    loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_modules)
    batch = next(iter(loader))

    valid_targets = batch.hit_target[batch.hit_mask]
    assert (valid_targets >= 0).all()
    assert (valid_targets <= batch.max_tracks).all()
    assert (batch.hit_target[~batch.hit_mask] == IGNORE_INDEX).all()
    # Consistency between hit_target > 0 and edge_target.sum()
    assert int((valid_targets > 0).sum()) == int(batch.edge_target.sum())
