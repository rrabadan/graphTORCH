"""Vectorized TORCH physics feature extraction (pure PyTorch, CPU/GPU/compile-safe).

All geometric and optical formulas are aligned with `TorchPID.jl`:
- `focus_slope` and `focus_ypath` match `ReverseMapping.jl` (`DEFAULT_PARAM_SLOPE` /
  `DEFAULT_PARAM_YPATH`, with `wedge_offset = radiator.depth / tan(wedge.theta)`).
- `track_emission_midpoint` projects each track to the quartz radiator midplane
  (`z0 = 0.5 * radiator.depth`) in the radiator coordinate system (`y0 in [0, H]`).
- Pairwise timing features are symmetric across mass hypotheses (`π, K, p`) and
  include both upward and bottom-reflected (downward) optical path residuals plus
  multi-scale Fourier encodings to resolve ~50–70 ps Cherenkov manifolds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn

from graphtorch.config import FeatureConfig, GeometryConfig
from graphtorch.io.dataset import ModuleBatch
from graphtorch.io.root import HIT_COL_INDEX, TRACK_COL_INDEX

# Representative fused-silica group velocity in TORCH (c / n_g with n_g ≈ 1.56 at ~3.5–4 eV).
QUARTZ_V_GROUP_REF_MM_PER_NS: float = 299.792458 / 1.56

TRACK_FEATURE_NAMES: tuple[str, ...] = (
    "x_norm",
    "y_norm",
    "x_dir",
    "y_dir",
    "z_dir",
    "log_p",
    "inv_p",
    "inv_p2",
    "pathlength_norm",
    "t0_norm",
    "t0_is_outlier",
)

HIT_FEATURE_NAMES: tuple[str, ...] = (
    "hit_x_norm",
    "hit_y_norm",
    "hit_t_norm",
    "focus_slope_norm",
    "focus_ypath_norm",
)


def eval_horner(x: torch.Tensor, coeffs: Sequence[float]) -> torch.Tensor:
    """Evaluate polynomial `c[0] + c[1]*x + c[2]*x^2 + ...` using Horner's method."""
    if not coeffs:
        return torch.zeros_like(x)
    out = torch.full_like(x, float(coeffs[-1]))
    for coeff in reversed(coeffs[:-1]):
        out = out * x + float(coeff)
    return out


def focus_slope(hit_y_mm: torch.Tensor, geom: GeometryConfig) -> torch.Tensor:
    """Map MCP focal-plane coordinate `hitY` (mm) to radiator entry slope `|dy/dz|`."""
    return eval_horner(hit_y_mm, geom.param_slope)


def focus_ypath(hit_y_mm: torch.Tensor, geom: GeometryConfig) -> torch.Tensor:
    """Total vertical path coordinate from radiator bottom to focusing block exit (mm)."""
    wedge_offset = geom.radiator_depth_mm / math.tan(geom.wedge_theta_rad)
    return eval_horner(hit_y_mm, geom.param_ypath) + geom.radiator_height_mm - wedge_offset


def particle_beta(momentum_gev: torch.Tensor, mass_gev: float) -> torch.Tensor:
    """Relativistic velocity `beta = p / sqrt(p^2 + m^2)` (clamped safe for padded zeros)."""
    p_safe = momentum_gev.clamp(min=1e-3)
    return p_safe / torch.sqrt(p_safe * p_safe + mass_gev * mass_gev)


def particle_tof(
    pathlength_mm: torch.Tensor,
    momentum_gev: torch.Tensor,
    mass_gev: float,
    c_light_mm_per_ns: float = 299.792458,
) -> torch.Tensor:
    """Time of flight `L / (c * beta)` in ns."""
    beta = particle_beta(momentum_gev, mass_gev)
    return pathlength_mm / (c_light_mm_per_ns * beta)


def track_emission_midpoint(
    x_coor_mm: torch.Tensor,
    y_coor_mm: torch.Tensor,
    x_dir: torch.Tensor,
    y_dir: torch.Tensor,
    z_dir: torch.Tensor,
    pathlength_mm: torch.Tensor,
    geom: GeometryConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project track to quartz radiator midpoint `(x0, y0, d0)` matching `ReverseMapping.jl`.

    `y0` is shifted by `+radiator_half_height_mm` so `y0 = 0` sits at the bottom mirror
    and `y0 = radiator_height_mm` sits at the top edge entering the wedge.
    """
    z0 = 0.5 * geom.radiator_depth_mm
    inv_zdir = 1.0 / z_dir.clamp(min=1e-3)
    x0 = x_coor_mm + z0 * (x_dir * inv_zdir)
    y0 = y_coor_mm + z0 * (y_dir * inv_zdir) + geom.radiator_half_height_mm
    d0 = pathlength_mm + z0 * inv_zdir
    return x0, y0, d0


@dataclass(frozen=True)
class PhysicsFeatures:
    """Extracted node, pairwise, and spatial-temporal tensors for a padded `ModuleBatch`."""

    track_x: torch.Tensor  # [B, T, track_dim] float32 (zeroed on padded tracks)
    hit_x: torch.Tensor  # [B, H, hit_dim] float32 (zeroed on padded hits)
    edge_x: torch.Tensor  # [B, T, H, edge_dim] float32 (zeroed on padded tracks or hits)
    hit_coords: torch.Tensor  # [B, H, 3] float32 normalized (hitX, hitY, hitT) for k-NN


class PhysicsFeatureExtractor(nn.Module):
    """Differentiable, stateless PyTorch module converting `ModuleBatch` into `PhysicsFeatures`."""

    def __init__(
        self,
        geometry: GeometryConfig | None = None,
        features: FeatureConfig | None = None,
    ) -> None:
        super().__init__()
        self.geometry = geometry or GeometryConfig()
        self.features = features or FeatureConfig()

        # Register small constant tensors as buffers so `.to(device)` moves them automatically.
        masses = torch.tensor(self.geometry.mass_hypotheses_gev, dtype=torch.float32)
        self.register_buffer("_masses_gev", masses, persistent=False)

        scales = torch.tensor(self.features.dt_fourier_scales_ns, dtype=torch.float32)
        if scales.numel() > 0 and torch.any(scales <= 0):
            raise ValueError("All dt_fourier_scales_ns must be strictly positive")
        omegas = (2.0 * math.pi) / scales if scales.numel() > 0 else torch.empty(0)
        self.register_buffer("_fourier_omegas", omegas, persistent=False)

    @property
    def track_dim(self) -> int:
        return len(TRACK_FEATURE_NAMES)

    @property
    def hit_dim(self) -> int:
        return len(HIT_FEATURE_NAMES)

    @property
    def edge_dim(self) -> int:
        n_geom = 5  # dx, dy_up, dy_dn, L_up, L_dn
        n_dt_base = 3  # dt_c, res_up_c, res_dn_c
        n_hyp = 2 * len(self.geometry.mass_hypotheses_gev) if self.features.use_multi_hyp_dt else 0
        n_fourier = 4 * len(self.features.dt_fourier_scales_ns)  # {up, dn} x {sin, cos} x scales
        return n_geom + n_dt_base + n_hyp + n_fourier

    def edge_feature_names(self) -> tuple[str, ...]:
        """Return ordered human-readable names matching `edge_x.shape[-1]`."""
        names = [
            "dx_norm",
            "dy_up_norm",
            "dy_dn_norm",
            "L_up_norm",
            "L_dn_norm",
            "dt_c_norm",
            "res_up_c_norm",
            "res_dn_c_norm",
        ]
        if self.features.use_multi_hyp_dt:
            for pid in self.geometry.pid_hypotheses:
                names.append(f"res_up_pid{pid}_norm")
                names.append(f"res_dn_pid{pid}_norm")
        for branch in ("up", "dn"):
            for scale in self.features.dt_fourier_scales_ns:
                names.append(f"sin_{branch}_{scale:g}ns")
                names.append(f"cos_{branch}_{scale:g}ns")
        return tuple(names)

    def forward(self, batch: ModuleBatch) -> PhysicsFeatures:
        geom = self.geometry
        fcfg = self.features

        tf = batch.track_features  # [B, T, 8]
        hf = batch.hit_features  # [B, H, 5]
        t_mask = batch.track_mask  # [B, T]
        h_mask = batch.hit_mask  # [B, H]
        pair_mask = t_mask[:, :, None] & h_mask[:, None, :]  # [B, T, H]

        # --- Unpack raw physical quantities ---
        x_coor = tf[..., TRACK_COL_INDEX["xCoor"]]
        y_coor = tf[..., TRACK_COL_INDEX["yCoor"]]
        x_dir = tf[..., TRACK_COL_INDEX["xDir"]]
        y_dir = tf[..., TRACK_COL_INDEX["yDir"]]
        z_dir = tf[..., TRACK_COL_INDEX["zDir"]]
        momentum = tf[..., TRACK_COL_INDEX["momentum"]]
        pathlength = tf[..., TRACK_COL_INDEX["pathlength"]]
        t0 = tf[..., TRACK_COL_INDEX["t0"]]

        hit_x = hf[..., HIT_COL_INDEX["hitX"]]
        hit_y = hf[..., HIT_COL_INDEX["hitY"]]
        hit_t = hf[..., HIT_COL_INDEX["hitT"]]

        # --- 1. Track Node Features [B, T, 11] ---
        p_safe = momentum.clamp(min=0.1)
        inv_p = 1.0 / p_safe
        log_p = torch.log(p_safe) - math.log(6.0)
        path_norm = (
            (pathlength - fcfg.pathlength_ref_mm) / fcfg.pathlength_scale_mm
        ).clamp(-10.0, 10.0)
        t0_norm = t0.clamp(-fcfg.t0_clip_ns, fcfg.t0_clip_ns) / fcfg.t0_scale_ns
        t0_outlier = (t0.abs() > fcfg.t0_clip_ns).to(tf.dtype)

        track_x = torch.stack(
            [
                x_coor / geom.radiator_half_width_mm,
                y_coor / geom.radiator_half_height_mm,
                x_dir,
                y_dir,
                z_dir,
                log_p,
                inv_p,
                inv_p * inv_p,
                path_norm,
                t0_norm,
                t0_outlier,
            ],
            dim=-1,
        )
        track_x = torch.where(t_mask[..., None], track_x, torch.zeros_like(track_x))

        # --- 2. Hit Node Features [B, H, 5] & Normalized Coords [B, H, 3] ---
        slope = focus_slope(hit_y, geom).clamp(min=1e-3)
        ypath = focus_ypath(hit_y, geom)

        hit_x_norm = hit_x / geom.radiator_half_width_mm
        hit_y_norm = hit_y / geom.detector_half_y_mm
        hit_t_norm = (hit_t - fcfg.hit_t_ref_ns) / fcfg.hit_t_scale_ns
        slope_norm = (slope - geom.param_slope[0]) / 0.5
        ypath_norm = (ypath - (geom.radiator_height_mm + 200.0)) / 50.0

        hit_coords = torch.stack([hit_x_norm, hit_y_norm, hit_t_norm], dim=-1)
        hit_coords = torch.where(h_mask[..., None], hit_coords, torch.zeros_like(hit_coords))

        hit_x_feat = torch.stack(
            [hit_x_norm, hit_y_norm, hit_t_norm, slope_norm, ypath_norm],
            dim=-1,
        )
        hit_x_feat = torch.where(h_mask[..., None], hit_x_feat, torch.zeros_like(hit_x_feat))

        # --- 3. Pairwise Track-Hit Optical & Timing Features [B, T, H, F_e] ---
        x0, y0, d0 = track_emission_midpoint(
            x_coor, y_coor, x_dir, y_dir, z_dir, pathlength, geom
        )
        inv_slope_sq_plus_1 = 1.0 + 1.0 / (slope * slope)  # [B, H]

        dx = hit_x[:, None, :] - x0[:, :, None]  # [B, T, H]
        dy_up = ypath[:, None, :] - y0[:, :, None]  # [B, T, H]
        dy_dn = ypath[:, None, :] + y0[:, :, None]  # [B, T, H]

        # Minimum m=0 quartz optical pathlengths (upward & bottom-reflected downward)
        l_up = torch.sqrt(dx * dx + (dy_up * dy_up) * inv_slope_sq_plus_1[:, None, :])
        l_dn = torch.sqrt(dx * dx + (dy_dn * dy_dn) * inv_slope_sq_plus_1[:, None, :])

        t_prop_up = l_up / QUARTZ_V_GROUP_REF_MM_PER_NS
        t_prop_dn = l_dn / QUARTZ_V_GROUP_REF_MM_PER_NS

        # Mass-agnostic timing (beta = 1 reference)
        t_emit_c = t0 + d0 / geom.c_light_mm_per_ns  # [B, T]
        dt_c = hit_t[:, None, :] - t_emit_c[:, :, None]  # [B, T, H]
        res_up_c = dt_c - t_prop_up
        res_dn_c = dt_c - t_prop_dn

        edge_parts: list[torch.Tensor] = [
            (dx / geom.radiator_width_mm).unsqueeze(-1),
            (dy_up / geom.radiator_height_mm).unsqueeze(-1),
            (dy_dn / (2.0 * geom.radiator_height_mm)).unsqueeze(-1),
            (l_up / 3000.0).unsqueeze(-1),
            (l_dn / 5000.0).unsqueeze(-1),
            (dt_c / 20.0).clamp(-10.0, 10.0).unsqueeze(-1),
            (res_up_c / 5.0).clamp(-10.0, 10.0).unsqueeze(-1),
            (res_dn_c / 5.0).clamp(-10.0, 10.0).unsqueeze(-1),
        ]

        # Symmetric multi-hypothesis (π, K, p) optical residuals [B, T, H, 2 * N_hyp]
        if fcfg.use_multi_hyp_dt and self._masses_gev.numel() > 0:
            # Broadcast over hypotheses: [B, T, N_hyp]
            p_exp = p_safe.unsqueeze(-1)
            m_exp = self._masses_gev.view(1, 1, -1)
            beta_hyp = p_exp / torch.sqrt(p_exp * p_exp + m_exp * m_exp)
            t_emit_hyp = t0.unsqueeze(-1) + d0.unsqueeze(-1) / (geom.c_light_mm_per_ns * beta_hyp)
            # dt_hyp: [B, T, H, N_hyp]
            dt_hyp = hit_t[:, None, :, None] - t_emit_hyp[:, :, None, :]
            res_up_hyp = ((dt_hyp - t_prop_up.unsqueeze(-1)) / 5.0).clamp(-10.0, 10.0)
            res_dn_hyp = ((dt_hyp - t_prop_dn.unsqueeze(-1)) / 5.0).clamp(-10.0, 10.0)
            # Interleave (up, dn) per hypothesis to match edge_feature_names()
            hyp_interleaved = torch.stack([res_up_hyp, res_dn_hyp], dim=-1).flatten(start_dim=-2)
            edge_parts.append(hyp_interleaved)

        # Multi-scale Fourier encodings of upward & downward timing residuals (50 ps – 30 ns)
        if self._fourier_omegas.numel() > 0:
            omegas = self._fourier_omegas.view(1, 1, 1, -1)
            for res in (res_up_c, res_dn_c):
                phases = res.unsqueeze(-1) * omegas  # [B, T, H, S]
                fourier_pair = torch.stack(
                    [torch.sin(phases), torch.cos(phases)], dim=-1
                ).flatten(start_dim=-2)
                edge_parts.append(fourier_pair)

        edge_x = torch.cat(edge_parts, dim=-1)
        edge_x = torch.where(pair_mask[..., None], edge_x, torch.zeros_like(edge_x))

        return PhysicsFeatures(
            track_x=track_x,
            hit_x=hit_x_feat,
            edge_x=edge_x,
            hit_coords=hit_coords,
        )
