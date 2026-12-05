# AIDA Weather Model — Project Guide

## Layout
- `src/models/` GNN surrogate, loss, satellite forward operators
- `src/scripts/` training (`train_aida_surrogate.py`) and forecast rollout (`run_aida_forecast.py`)
- `src/utils/` diagnostics, verification and plotting
- `data/` data download, interpolation and Zarr packing
- `graph/` icosahedral mesh / graph construction
- Jobs run on Slurm (`*.slurm`); environment comes from `svg.env`.

## Standards
- Python: `uvx ruff check .` and `uvx ruff format --check .` must pass (config: `ruff.toml` at repo root).
- Shell/Slurm/env: `uvx --from shellcheck-py shellcheck -s bash <files>` must pass; keep LF line endings (`.gitattributes`).
- Always `cd ... || exit 1` before any `rm -rf`. Quote all variable expansions.
- Do not reformat code snippets inside Markdown docs.

## Git workflow
- Branch from `develop`; never commit to `develop` directly.
- PRs go from fork `huangwei0123/aiweathermodel` to upstream `weihuang-jedi/starviewerweathermodel` (`develop`).
- Call out behavior-changing fixes (Slurm jobs, training/forecast numerics) at the top of PR descriptions.

## Agent workflow
Agents live in `.claude/agents/`. For any non-trivial change, use them in this order:

1. **planner** — analyze the code and produce a step-by-step plan. No edits.
2. **generator** — implement the approved plan.
3. **evaluator** — run lint / syntax / compile checks and review the diff; report PASS/FAIL.
   On FAIL, send the findings back to **generator** and re-evaluate.
4. **documenter** — update docs, README and docstrings; draft the commit message and PR description.

Small, obvious edits (typos, one-line fixes) may skip planner, but always run evaluator before committing.
