import math
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from graphtorch.config import FeatureConfig, GeometryConfig
from graphtorch.io import (
    HIT_FLOAT_COLUMNS,
    TRACK_FLOAT_COLUMNS,
    ModuleBatch,
    TorchModuleDataset,
    collate_modules,
    load_or_build_module_store,
)
from graphtorch.physics import (
    HIT_FEATURE_NAMES,
    TRACK_FEATURE_NAMES,
    PhysicsFeatureExtractor,
    focus_slope,
    focus_ypath,
    particle_tof,
    track_emission_midpoint,
)


def _make_batch(seed: int = 0) -> ModuleBatch:
    g = torch.Generator().manual_seed(seed)
    bsz, max_t, max_h = 2, 4, 6
    tf = torch.zeros((bsz, max_t, len(TRACK_FLOAT_COLUMNS)), dtype=torch.float32)
    hf = torch.zeros((bsz, max_h, len(HIT_FLOAT_COLUMNS)), dtype=torch.float32)
    t_mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    h_mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, True, False],
        ]
    )

    # Populate valid tracks with realistic TORCH kinematics
    for b in range(bsz):
        nt = int(t_mask[b].sum())
        nh = int(h_mask[b].sum())
        tf[b, :nt, 0] = torch.empty(nt).uniform_(-300.0, 300.0, generator=g)  # xCoor
        tf[b, :nt, 1] = torch.empty(nt).uniform_(-1200.0, 1200.0, generator=g)  # yCoor
        tf[b, :nt, 2] = torch.empty(nt).uniform_(-0.5, 0.5, generator=g)  # xDir
        tf[b, :nt, 3] = torch.empty(nt).uniform_(0.0, 0.2, generator=g)  # yDir
        tf[b, :nt, 4] = torch.empty(nt).uniform_(0.8, 0.99, generator=g)  # zDir
        tf[b, :nt, 5] = torch.empty(nt).uniform_(1.5, 25.0, generator=g)  # momentum
        tf[b, :nt, 6] = torch.empty(nt).uniform_(9300.0, 10000.0, generator=g)  # pathlength
        tf[b, :nt, 7] = torch.empty(nt).uniform_(-0.5, 0.5, generator=g)  # t0

        hf[b, :nh, 0] = torch.empty(nh).uniform_(-320.0, 320.0, generator=g)  # hitX
        hf[b, :nh, 1] = torch.empty(nh).uniform_(-26.0, 26.0, generator=g)  # hitY
        hf[b, :nh, 2] = torch.empty(nh).uniform_(40.0, 65.0, generator=g)  # hitT
        hf[b, :nh, 3] = hf[b, :nh, 0]  # hitLocX
        hf[b, :nh, 4] = torch.empty(nh).uniform_(1190.0, 1300.0, generator=g)  # hitLocY

    return ModuleBatch(
        track_features=tf,
        hit_features=hf,
        track_mask=t_mask,
        hit_mask=h_mask,
        hit_target=torch.zeros((bsz, max_h), dtype=torch.int64),
        edge_target=torch.zeros((bsz, max_t, max_h), dtype=torch.bool),
        track_pid=torch.full((bsz, max_t), 211, dtype=torch.int32),
        hit_is_downward=torch.zeros((bsz, max_h), dtype=torch.bool),
        n_tracks=t_mask.sum(dim=1).to(torch.int32),
        n_hits=h_mask.sum(dim=1).to(torch.int32),
        event_number=torch.tensor([1, 2], dtype=torch.int64),
        module_id=torch.tensor([1, 2], dtype=torch.int32),
    )


def test_focus_polynomials_match_torchpid_reverse_mapping() -> None:
    geom = GeometryConfig()
    y_vals = torch.tensor([-26.5, 0.0, 26.5], dtype=torch.float64)
    slope = focus_slope(y_vals, geom)
    ypath = focus_ypath(y_vals, geom)

    # At hitY = 0: slope == param_slope[0], ypath == param_ypath[0] + H - depth/tan(theta)
    wedge_offset = geom.radiator_depth_mm / math.tan(geom.wedge_theta_rad)
    assert slope[1].item() == pytest.approx(1.31035, rel=1e-6)
    assert ypath[1].item() == pytest.approx(211.098 + 2500.0 - wedge_offset, rel=1e-6)
    # Monotonically increasing over MCP active height [-26.5, +26.5] mm
    assert slope[0] < slope[1] < slope[2]
    assert ypath[0] < ypath[1] < ypath[2]


def test_particle_tof_differences_match_kinematics() -> None:
    geom = GeometryConfig()
    m_pi, m_k, m_p = geom.mass_hypotheses_gev
    L = torch.tensor([9600.0, 9600.0, 9600.0], dtype=torch.float64)
    p = torch.tensor([2.0, 5.0, 10.0], dtype=torch.float64)

    t_pi = particle_tof(L, p, m_pi, geom.c_light_mm_per_ns)
    t_k = particle_tof(L, p, m_k, geom.c_light_mm_per_ns)
    t_p = particle_tof(L, p, m_p, geom.c_light_mm_per_ns)

    # Known TORCH ToF separation over L = 9.6 m (ns)
    assert (t_k - t_pi).tolist() == pytest.approx([0.8832, 0.1432, 0.0359], abs=5e-4)
    assert (t_p - t_pi).tolist() == pytest.approx([3.2709, 0.5465, 0.1375], abs=5e-4)


def test_track_emission_midpoint_matches_reverse_mapping() -> None:
    geom = GeometryConfig()
    x0, y0, d0 = track_emission_midpoint(
        torch.tensor([10.0]),
        torch.tensor([-250.0]),
        torch.tensor([0.2]),
        torch.tensor([0.1]),
        torch.tensor([0.8]),
        torch.tensor([9600.0]),
        geom,
    )
    # z0 = 5.0 mm -> x0 = 10 + 5*(0.2/0.8)=11.25, y0 = -250 + 5*(0.1/0.8) + 1250 = 1000.625
    assert x0.item() == pytest.approx(11.25)
    assert y0.item() == pytest.approx(1000.625)
    assert d0.item() == pytest.approx(9606.25)


@pytest.mark.parametrize(
    ("use_multi_hyp", "fourier_scales"),
    [
        (True, (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)),
        (False, (0.1, 1.0)),
        (True, ()),
    ],
)
def test_feature_shapes_and_names_consistent(
    use_multi_hyp: bool, fourier_scales: tuple[float, ...]
) -> None:
    fcfg = FeatureConfig(
        use_multi_hyp_dt=use_multi_hyp,
        dt_fourier_scales_ns=fourier_scales,
    )
    extractor = PhysicsFeatureExtractor(GeometryConfig(), fcfg)
    batch = _make_batch()
    feats = extractor(batch)

    assert feats.track_x.shape == (2, 4, extractor.track_dim)
    assert feats.hit_x.shape == (2, 6, extractor.hit_dim)
    assert feats.edge_x.shape == (2, 4, 6, extractor.edge_dim)
    assert feats.hit_coords.shape == (2, 6, 3)
    assert len(TRACK_FEATURE_NAMES) == extractor.track_dim
    assert len(HIT_FEATURE_NAMES) == extractor.hit_dim
    assert len(extractor.edge_feature_names()) == extractor.edge_dim


def test_padding_invariance_and_finite_gradients() -> None:
    extractor = PhysicsFeatureExtractor()
    batch_a = _make_batch(seed=1)

    # Corrupt all padded track and hit slots with extreme non-zero garbage (and keep zeros too)
    tf_b = batch_a.track_features.clone()
    hf_b = batch_a.hit_features.clone()
    tf_b[~batch_a.track_mask] = 9999.0
    hf_b[~batch_a.hit_mask] = -9999.0
    batch_b = ModuleBatch(
        track_features=tf_b,
        hit_features=hf_b,
        track_mask=batch_a.track_mask,
        hit_mask=batch_a.hit_mask,
        hit_target=batch_a.hit_target,
        edge_target=batch_a.edge_target,
        track_pid=batch_a.track_pid,
        hit_is_downward=batch_a.hit_is_downward,
        n_tracks=batch_a.n_tracks,
        n_hits=batch_a.n_hits,
        event_number=batch_a.event_number,
        module_id=batch_a.module_id,
    )

    feats_a = extractor(batch_a)
    feats_b = extractor(batch_b)

    assert torch.equal(feats_a.track_x, feats_b.track_x)
    assert torch.equal(feats_a.hit_x, feats_b.hit_x)
    assert torch.equal(feats_a.edge_x, feats_b.edge_x)
    assert torch.equal(feats_a.hit_coords, feats_b.hit_coords)

    # Padded slots must be strictly zero
    assert (feats_a.track_x[~batch_a.track_mask] == 0.0).all()
    assert (feats_a.hit_x[~batch_a.hit_mask] == 0.0).all()
    pair_mask = batch_a.track_mask[:, :, None] & batch_a.hit_mask[:, None, :]
    assert (feats_a.edge_x[~pair_mask] == 0.0).all()

    # Gradients through padded all-zero slots must stay finite (no 0 * inf -> NaN)
    tf_grad = batch_a.track_features.clone().requires_grad_(True)
    hf_grad = batch_a.hit_features.clone().requires_grad_(True)
    batch_grad = ModuleBatch(
        track_features=tf_grad,
        hit_features=hf_grad,
        track_mask=batch_a.track_mask,
        hit_mask=batch_a.hit_mask,
        hit_target=batch_a.hit_target,
        edge_target=batch_a.edge_target,
        track_pid=batch_a.track_pid,
        hit_is_downward=batch_a.hit_is_downward,
        n_tracks=batch_a.n_tracks,
        n_hits=batch_a.hit_is_downward.sum(dim=1).to(torch.int32),
        event_number=batch_a.event_number,
        module_id=batch_a.module_id,
    )
    feats_g = extractor(batch_grad)
    loss = feats_g.track_x.sum() + feats_g.hit_x.sum() + feats_g.edge_x.sum()
    loss.backward()
    assert tf_grad.grad is not None and torch.isfinite(tf_grad.grad).all()
    assert hf_grad.grad is not None and torch.isfinite(hf_grad.grad).all()
    assert (tf_grad.grad[~batch_a.track_mask] == 0.0).all()
    assert (hf_grad.grad[~batch_a.hit_mask] == 0.0).all()


def test_permutation_equivariance() -> None:
    extractor = PhysicsFeatureExtractor()
    batch = _make_batch(seed=2)
    feats = extractor(batch)

    t_perm = torch.tensor([1, 0, 2, 3])
    h_perm = torch.tensor([2, 0, 1, 4, 3, 5])
    batch_perm = ModuleBatch(
        track_features=batch.track_features[:, t_perm],
        hit_features=batch.hit_features[:, h_perm],
        track_mask=batch.track_mask[:, t_perm],
        hit_mask=batch.hit_mask[:, h_perm],
        hit_target=batch.hit_target[:, h_perm],
        edge_target=batch.edge_target[:, t_perm][:, :, h_perm],
        track_pid=batch.track_pid[:, t_perm],
        hit_is_downward=batch.hit_is_downward[:, h_perm],
        n_tracks=batch.n_tracks,
        n_hits=batch.n_hits,
        event_number=batch.event_number,
        module_id=batch.module_id,
    )
    feats_perm = extractor(batch_perm)

    assert torch.allclose(feats_perm.track_x, feats.track_x[:, t_perm], atol=1e-6)
    assert torch.allclose(feats_perm.hit_x, feats.hit_x[:, h_perm], atol=1e-6)
    assert torch.allclose(
        feats_perm.edge_x, feats.edge_x[:, t_perm][:, :, h_perm], atol=1e-6
    )


@pytest.mark.data
def test_physics_features_on_real_root_batches() -> None:
    path = Path("data/gnn-inputs-train.root")
    if not path.exists():
        pytest.skip("data/gnn-inputs-train.root not available")

    store, _ = load_or_build_module_store(path, "data/cache")
    ds = TorchModuleDataset(store, indices=list(range(512)))
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_modules)
    extractor = PhysicsFeatureExtractor()

    for batch in loader:
        feats = extractor(batch)
        assert torch.isfinite(feats.track_x).all()
        assert torch.isfinite(feats.hit_x).all()
        assert torch.isfinite(feats.edge_x).all()
        assert float(feats.track_x.abs().max()) <= 10.5
        assert float(feats.edge_x.abs().max()) <= 10.5
