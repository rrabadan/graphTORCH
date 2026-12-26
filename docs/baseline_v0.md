# v0 POC Baseline & Reference Benchmarks

This document records the measured performance of the archived `v0-poc-baseline` prototype (git tag `v0-poc-baseline`, commit `c8b2ebb`) alongside the `TorchPID.jl` analytical reconstruction benchmarks on the same workstation (AMD Ryzen 9 PRO 8945HS, 16 logical threads).

All v1 PRs are evaluated against these reference numbers using a strict **event-grouped** train/val split on `data/gnn-inputs-train.root` and untouched evaluation on `data/gnn-inputs-test.root`.

---

## 1. Dataset Characteristics (`gnn-inputs-train.root`)

| Property | Value |
| :--- | :--- |
| Entries (module-events) | `88,421` (`10,912` unique `eventNumber`s; ~8.1 modules/event) |
| Tracks per module | `min=1`, `median=1`, `mean=2.19`, `p95=6`, `max=19` (`50.8%` single-track) |
| Hits per module | `min=2`, `median=113`, `mean=136.87`, `p95=326`, `max=896` |
| Dense `track × hit` edges | `33,440,931` total; `1,515,807` positive (`4.53%`) |
| Unmatched (background) hits | `~84.6%` of all hits, originating from `median=12` (`mean=15.1`, `max=59`) un-reconstructed tracks/module |
| Downward-emitted signal photons | `41.1%` (bottom-reflected before reaching focusing block) |
| Top track species (`|pid|`) | `π` (`211`): `143,764`; `K` (`321`): `20,876`; `p` (`2212`): `16,424`; `e` (`11`): `12,143`; `μ` (`13`): `769` |

---

## 2. Archived `v0-poc-baseline` Association Metrics

Measured with `models/graphtorch_model.pth` (`75,521` parameters, 1-round `InteractionNetwork`, `BCEWithLogitsLoss` with batch-1 `pos_weight`) on 3,000 held-out modules (seeded 80/20 module split; note v0 had no event-grouping):

| Slice | ROC-AUC | PR-AUC | Recall @ 0.80 | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Overall Val** | `0.9047` | `0.4133` | `0.5192` | Best F1 = `0.4155` (@ `0.80`: Purity `34.6%`, Eff `51.9%`); @ `0.50`: Purity `15.8%`, Eff `85.3%` |
| `nTracks == 1` | `0.9278` | `0.5399` | — | Single reconstructed track |
| `nTracks > 1` | `0.8979` | `0.3777` | — | `24.8%` of hits claimed by `>1` track at `thr=0.50` |
| Upward photons | `0.9167` | `0.4532` | `0.5691` | Direct optical path |
| Downward photons | `0.8842` | `0.3713` | `0.4380` | Bottom-reflected path |
| Pions (`211`) | `0.9057` | `0.4295` | `0.5244` | Matches v0 hardcoded pion ToF |
| Kaons (`321`) | `0.9110` | `0.4115` | `0.4973` | — |
| Protons (`2212`) | `0.8966` | `0.3279` | `0.4329` | Degraded by pion-only ToF prior |
| **Protons (`p < 4 GeV`)** | `0.8588` | `0.1989` | `0.3789` | `ToF(p) - ToF(π) = 0.8–3.3 ns` |

### Key Deficiencies Identified in v0
1. `RelationalProcessor` discarded `h_interaction` before classification, passing raw `h_edge` instead.
2. `evaluate.py` constructed `DataLoader` prior to slicing, leaking 80% training data into `roc_curve.png`.
3. `t0` was left unscaled (`max = 34.09 ns`), and `pathlength` / `zDir` were omitted from track features.
4. Hardcoded pion mass hypothesis in `delta_t` degraded low-momentum proton association.
5. Independent edge BCE allowed `24.8%` multi-track hit conflicts and distorted calibration via `pos_weight`.
6. Unnormalized `scatter(..., reduce='add')` over 450× degree variation (`2..896` hits/track).

---

## 3. Speed & Throughput Reference (`v0` vs. `TorchPID.jl`)

| Implementation | Scope | Workload | Hardware | Latency | Throughput |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `TorchPID.jl` (`HitCoordinate`) | Full 18-mod PID (3 hyps, 1k MC eff.) | `103.3` tracks / `4,462` hits (`16.4` active mods) | CPU 1T / 16T | `67.49 ms` / **`8.96 ms`** | `14.8` / **`136.5 ev/s`** |
| `TorchPID.jl` (`PixelHit` 9-pt) | Full 1-mod PID | `5` tracks / `123.8` hits | CPU 1T / 16T | `7.67 ms` / `0.88 ms` | `130.3` / `1,137 mod/s` |
| `graphTORCH v0` (1 MP layer) | Stage 1 Assoc. only | Dataset avg (`2.2` tracks / `137` hits) | CPU 8T eager | `0.23–0.37 ms/mod` (~`3.8–6.0 ms` / `16.4` mods) | `2.7k–4.4k mod/s` |
| `graphTORCH v0` (1 MP layer) | Stage 1 Assoc. only | Heavy module (`15` tracks × `700` hits) | CPU 8T eager | **`3.68 ms` / module** | `272 mod/s` |
