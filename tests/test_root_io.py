from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import torch
import uproot

from graphtorch.io.root import (
    HIT_FLOAT_COLUMNS,
    TRACK_FLOAT_COLUMNS,
    ModuleStore,
    cache_key_for_root,
    load_or_build_module_store,
    read_root_to_module_store,
    resolve_branch_mapping,
)


def _write_synthetic_root(
    path: Path,
    *,
    track_id_branch: str = "trackId",
    module_branch: str = "module",
    include_empty_entry: bool = False,
    inject_nan: bool = False,
) -> Path:
    n_tracks = [2, 1] + ([0] if include_empty_entry else [])
    n_hits = [4, 3] + ([2] if include_empty_entry else [])

    rng = np.random.default_rng(7)

    def _ragged(low: float, high: float, counts: list[int]) -> ak.Array:
        return ak.Array([rng.uniform(low, high, n).astype(np.float32).tolist() for n in counts])

    x_coor = [rng.uniform(-300, 300, nt).astype(np.float32).tolist() for nt in n_tracks]
    if inject_nan:
        x_coor[0][0] = float("nan")

    ev_nums = [101, 102] + ([103] if include_empty_entry else [])
    mod_ids = [3, 7] + ([9] if include_empty_entry else [])
    data = {
        "runNumber": np.array([256293] * len(n_tracks), dtype=np.int32),
        "eventNumber": np.array(ev_nums, dtype=np.int32),
        module_branch: np.array(mod_ids, dtype=np.int32),
        track_id_branch: ak.Array([[10, 20], [5]] + ([[]] if include_empty_entry else [])),
        "pid": ak.Array([[211, -321], [2212]] + ([[]] if include_empty_entry else [])),
        "xCoor": ak.Array(x_coor),
        "yCoor": _ragged(-1200, 1200, n_tracks),
        "xDir": _ragged(-0.5, 0.5, n_tracks),
        "yDir": _ragged(0.0, 0.2, n_tracks),
        "zDir": _ragged(0.8, 0.99, n_tracks),
        "momentum": _ragged(2.0, 20.0, n_tracks),
        "pathlength": _ragged(9300, 9900, n_tracks),
        "t0": _ragged(-0.3, 0.3, n_tracks),
        "hitX": _ragged(-320, 320, n_hits),
        "hitY": _ragged(-26, 26, n_hits),
        "hitT": _ragged(40, 65, n_hits),
        "hitLocX": _ragged(-320, 320, n_hits),
        "hitLocY": _ragged(1190, 1300, n_hits),
        # Float-encoded hitTrackId matching real ROOT tuples
        "hitTrackId": ak.Array(
            [[10.0, 20.0, 99.0, 10.0], [5.0, 88.0, 5.0]]
            + ([[1.0, 2.0]] if include_empty_entry else [])
        ),
        "hitIsDownward": ak.Array(
            [[False, True, False, True], [True, False, False]]
            + ([[False, True]] if include_empty_entry else [])
        ),
    }

    with uproot.recreate(path) as f:
        f.mktree("events", data)
    return path


def test_resolve_branch_mapping_aliases_and_missing() -> None:
    branches = [
        "runNumber",
        "eventNumber",
        "moduleID",
        "trackID",
        "pid",
        *TRACK_FLOAT_COLUMNS,
        *HIT_FLOAT_COLUMNS,
        "hitTrackID",
        "hitIsDownward",
    ]
    mapping = resolve_branch_mapping(branches)
    assert mapping["trackId"] == "trackID"
    assert mapping["module"] == "moduleID"
    assert mapping["hitTrackId"] == "hitTrackID"

    with pytest.raises(ValueError, match="missing required branches"):
        resolve_branch_mapping(["runNumber", "eventNumber"])


@pytest.mark.parametrize(
    ("track_id_branch", "module_branch"),
    [("trackId", "module"), ("trackID", "moduleID")],
)
def test_read_root_normalizes_schema_and_filters_empty(
    tmp_path: Path, track_id_branch: str, module_branch: str
) -> None:
    root_path = _write_synthetic_root(
        tmp_path / "sample.root",
        track_id_branch=track_id_branch,
        module_branch=module_branch,
        include_empty_entry=True,
    )
    store = read_root_to_module_store(root_path, tree_name="events")

    assert len(store) == 2
    assert store.total_tracks == 3
    assert store.total_hits == 7
    assert store.track_features.shape == (3, len(TRACK_FLOAT_COLUMNS))
    assert store.hit_features.shape == (7, len(HIT_FLOAT_COLUMNS))
    assert store.track_id.dtype == torch.int32
    assert store.hit_track_id.dtype == torch.int32
    assert store.hit_is_downward.dtype == torch.bool

    mod0 = store.get_module(0)
    assert mod0.event_number == 101
    assert mod0.module_id == 3
    assert mod0.num_tracks == 2
    assert mod0.num_hits == 4
    assert mod0.track_id.tolist() == [10, 20]
    assert mod0.hit_track_id.tolist() == [10, 20, 99, 10]
    assert mod0.hit_is_downward.tolist() == [False, True, False, True]


def test_read_root_rejects_non_finite(tmp_path: Path) -> None:
    root_path = _write_synthetic_root(tmp_path / "nan.root", inject_nan=True)
    with pytest.raises(ValueError, match="Non-finite"):
        read_root_to_module_store(root_path)


def test_cache_roundtrip_and_invalidation(tmp_path: Path) -> None:
    root_path = _write_synthetic_root(tmp_path / "train.root")
    cache_dir = tmp_path / "cache"

    store1, cache_path1 = load_or_build_module_store(root_path, cache_dir)
    assert cache_path1.exists()

    # Second load hits the same cache path and returns identical tensors.
    store2, cache_path2 = load_or_build_module_store(root_path, cache_dir)
    assert cache_path2 == cache_path1
    assert torch.equal(store1.track_features, store2.track_features)
    assert torch.equal(store1.hit_track_id, store2.hit_track_id)

    # Different max_entries produces a distinct cache key.
    key_sub = cache_key_for_root(root_path, max_entries=1)
    assert key_sub != cache_path1.name

    # Modifying source file invalidates the cache key.
    root_path2 = _write_synthetic_root(tmp_path / "train.root", include_empty_entry=True)
    assert cache_key_for_root(root_path2) != cache_path1.name


def test_module_store_index_errors(tmp_path: Path) -> None:
    root_path = _write_synthetic_root(tmp_path / "idx.root")
    store = read_root_to_module_store(root_path)
    assert store.get_module(-1).event_number == 102
    with pytest.raises(IndexError):
        store.get_module(2)
    with pytest.raises(IndexError):
        store.get_module(-3)


@pytest.mark.data
@pytest.mark.parametrize(
    "filename",
    ["data/gnn-inputs-train.root", "data/gnn-inputs-test.root"],
)
def test_real_root_files_parse_identically(filename: str, tmp_path: Path) -> None:
    path = Path(filename)
    if not path.exists():
        pytest.skip(f"{filename} not available")

    store, cache_path = load_or_build_module_store(
        path, tmp_path / "cache", tree_name="events", max_entries=500
    )
    assert len(store) == 500
    assert store.track_features.shape[1] == len(TRACK_FLOAT_COLUMNS)
    assert store.hit_features.shape[1] == len(HIT_FLOAT_COLUMNS)
    assert torch.isfinite(store.track_features).all()
    assert torch.isfinite(store.hit_features).all()

    reloaded = ModuleStore.load(cache_path)
    assert len(reloaded) == len(store)
    assert torch.equal(reloaded.event_number, store.event_number)
