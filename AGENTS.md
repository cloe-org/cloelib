# AGENTS.md

Instructions for AI coding agents working in `cloelib`. Humans: see [CONTRIBUTING.md](CONTRIBUTING.md) and the [PR template](.github/pull_request_template.md).

## Project

`cloelib` is the Python library behind the CLOE cosmological analysis for Euclid: cosmology backends, observable kernels and summary statistics, written to be JAX-compatible. It is used by `cosmolib`, `cloelike` and `cloerun`, so public signatures and units are relied on downstream.

Where to look first (do not guess, read the code and docs):

- `cloelib/cosmology/`: `Background` / `Perturbations` protocols in `cosmology.py` and one module per backend. Read the protocol before editing a backend.
- `cloelib/observables/`, `cloelib/summary_statistics/`, `cloelib/utils/`, `cloelib/profiling/`, `cloelib/auxiliary/`.
- `tests/`: pytest suite. `docs/` + `mkdocs.yml`: documentation, see [docs/code_structure/](docs/code_structure/index.md).
- Installation and optional extras: [docs/installation.md](docs/installation.md) and `[project.optional-dependencies]` in `pyproject.toml`.

## Commands

Run from the repository root, inside the `cloe-org-env` environment (see the installation page).

```bash
pre-commit run --all-files --show-diff-on-failure   # ruff, prettier, file hygiene, ty
ty check                                            # only covers cloelib/cosmology and cloelib/observables
python -m pytest tests/test_<file>.py               # targeted tests
python -m pytest tests/test_<file>.py::test_<name>  # single test
```

CI runs style, then tests, then build, on Python 3.12 with the extras listed in `.github/workflows/ci.yaml`. GitHub CI is the final authority; local runs are supporting evidence.

## Tests and optional backends

- Run the tests of the files you changed, plus their direct dependents. Do not run the full `python -m pytest` suite by default.
- **Ask the human before running tests that need a heavy or optional backend** (CAMB, CLASS, hi_class, mochi_class, emulators such as BACCO, EuclidEmulator2, HMcode2020Emu, ReACT, cosmopower-jax). They are slow, may download data, and need the matching extra.
- If a backend is not installed or a test was not run, say so explicitly in your final report. Never present unrun checks as passing.
- Add or update tests for every behaviour change; for bug fixes add a regression test. Use explicit tolerances (`rtol`, `atol`).

## Code conventions

Formatting and imports are enforced by `ruff` and `prettier`; do not restate or fight them. What the linters do not catch:

- **JAX compatibility**: no side effects and no in-place mutation of arrays in code that may be traced (`jit`, `vmap`, `grad`). Use `.at[...]` updates and functional style. Avoid Python control flow on traced values.
- **Units and defaults**: never change units or defaults silently. Units are explicit (`km/s/Mpc`, `1/Mpc`, `Mpc`).
- **Readable over clever**: prefer a few extra clear lines to compact or niche constructs. Maintainers must be able to follow every line.
- **Minimal diffs**: change only what the task requires. Do not rewrite, rename, reformat or reorganise code you were not asked to touch, and do not remove optional backend support unless asked. If the task does require modifying code outside the component it is about (auxiliary helpers, protocols, interpolation routines, etc.), explain to the human why before making the change, so they can decide whether it belongs in this PR. If you notice a problem outside the task's scope, tell the human and suggest opening a separate issue rather than fixing it in the same PR.
- **Docstrings**: NumPy style, short, describing parameters, returns and units. Do not write long docstrings that hide the useful information.
- **Public API**: if you change it, update the docstrings and the pages under `docs/` (`docs/api.md` is the API reference).
- Do not add stray files (`NOTES.md`, `PLAN.md`, `SUMMARY.md`, scratch scripts), data files, binaries or commented-out code to the repository.

## Git and pull-request workflow

- One branch per issue, branched from `main`. The PR title must be `gh-<issue number>: <description>` (CI check `PR Title`).
- **Never `git push`, and never commit or stage unless the human explicitly asks.** When asked, stage named files only and show what will be committed first.
- Follow the [PR template](.github/pull_request_template.md). **Never tick the PR-template checkboxes on the human's behalf** (in particular "I have reviewed and understand ..."), and do not write the AI-assistance answer as if no AI was used. If asked to draft a PR description, leave those for the human and say that they must be completed. If asked to draft the AI Assistance section, state your harness and exact model name/version.
- Remind the human that they are responsible for this PR: they must review every changed line, understand it, and explain in their own words in the PR summary what it does and why. The `PR Description` CI check reports which required items are missing.
- Design questions or API changes that go beyond the issue: stop and ask the human to discuss with @cloe-org/cloe-maintainers first, as described in [CONTRIBUTING.md](CONTRIBUTING.md).
- **Do not edit this file** (`AGENTS.md`), unless the human tells you they are a cloelib maintainer and asks for it. Only @cloe-org/cloe-maintainers change it. If it looks outdated or wrong for the task at hand, tell the human so they can report it to the maintainers instead of changing it yourself.

## Limits of this file

These instructions are advisory. Rules that can be enforced mechanically belong in tooling (pre-commit, CI), not here. Keep this file short and only add what changes agent behaviour.
