# graphTORCH

`graphTORCH` is a pure-PyTorch neural reconstruction framework for the LHCb TORCH detector, designed as a fast ML alternative to the analytical unbinned reconstruction in `TorchPID.jl`.

- **Stage 1 (current focus):** Track–Hit photon association per optically isolated TORCH module.
- **Stage 2 (planned):** Joint end-to-end Particle Identification ($\pi / K / p$ separation).

See [docs/baseline_v0.md](docs/baseline_v0.md) for recorded baseline metrics and `TorchPID.jl` latency targets.

## Installation

Local development (managed with `uv`):

```bash
uv sync
```

Google Colab / pip editable install (pure PyTorch):

```bash
pip install -e .
```

## Development Checks

```bash
uv run pytest
uv run ruff check .
```
