# AGENTS.md

Guidance for coding agents working on PyPEF (Pythonic Protein Engineering Framework).
User-facing docs live in [README.md](README.md). This file covers how to work on the code.

## Project at a glance

- Python package `pypef/`, Python >= 3.10 (CI tests 3.10–3.14 on Ubuntu and Windows).
- Entry points (see [pyproject.toml](pyproject.toml)):
  - `pypef` → `pypef.main:run_main`, a docopt-based CLI. The usage docstring at the top of
    [pypef/main.py](pypef/main.py) **is** the argument parser: when you add or rename a
    flag, update that docstring.
  - `pypef-gui` / `pypef-gui-cli` → `pypef.gui.qt_window:run_app` (PySide6, optional extra `[gui]`).
- The version is set in [pypef/\_\_init\_\_.py](pypef/__init__.py) (`__version__`) and
  read dynamically by setuptools.

## Layout

| Path | Contents |
|------|----------|
| `pypef/main.py` | CLI docstring, argument validation, dispatch to `ml` / `hybrid` / `directevo` runners |
| `pypef/ml/` | Pure-ML models (encodings: AAindex, one-hot, DCA; regressors), `ml/AAindex/` data |
| `pypef/dca/` | DCA encodings: plmc `.params` reader, GREMLIN inference |
| `pypef/hybrid/` | Hybrid modeling (MERGE: DCA/PLM zero-shot plus supervised ensemble), model pickling |
| `pypef/plm/` | Protein language models: ESM, ProSST (`prosst_structure/`), ProteinMPNN (`pmpnn/`, bundled weights), LoRA tuning |
| `pypef/gaussian_process/` | GP embedding optimization, Kermut structure kernel |
| `pypef/utils/` | Splits, learning/test sets, SSM, directed evolution, low-N / extrapolation, plotting, metrics |
| `pypef/gui/` | Qt GUI wrapping the CLI |
| `tests/` | pytest suite; `tests/gui/` and `tests/cli/` (pip install, wheel packaging, version) |
| `scripts/` | Not shipped. Benchmarks (ProteinGym), CLI smoke tests, CI-local runner, notebooks |
| `datasets/` | Example data (ANEH, avGFP). The `.params` and `.sto` files are **git-lfs** |

Package data shipped in the wheel is listed under `[tool.setuptools.package-data]` in
`pyproject.toml`. If you add a non-Python file that must ship, add it there as well;
`tests/cli/test_wheel_packaging.py` checks this.

## Setup

```bash
pip install -r requirements.txt     # CUDA torch via the cu128 extra index, plus pytest etc.
pip install -e .[gui]               # optional: editable install with the GUI
```

PLM tests download models from the Hugging Face Hub. Set `HF_TOKEN` to avoid rate limits.

### git-lfs files

`*.params` (plmc DCA parameters) and `*.sto` (Stockholm MSAs) are stored with git-lfs
(see [.gitattributes](.gitattributes)):

- `datasets/ANEH/ANEH_72.6.params`, `datasets/ANEH/ANEH_jhmmer.sto`
- `datasets/AVGFP/uref100_avgfp_jhmmer_119_plmc_42.6.params`, `datasets/AVGFP/uref100_avgfp_jhmmer_119.sto`

Without git-lfs, a clone contains only small text pointer files in their place
(`version https://git-lfs.github.com/spec/v1` / `oid sha256:...` / `size ...`). To get the
real files:

```bash
git lfs install            # once per machine
git lfs pull               # download all LFS objects of the current checkout
git lfs pull --include="datasets/ANEH/ANEH_72.6.params"   # or a single file
git lfs ls-files           # '*' = real file checked out, '-' = pointer only
```

Alternatively, download a file directly through its `raw/` URL. A `blob/` URL returns the
HTML page instead. For example (about 200 MB):

```bash
curl -L -o datasets/ANEH/ANEH_72.6.params \
  https://github.com/niklases/PyPEF/raw/main/datasets/ANEH/ANEH_72.6.params
```

Or generate the `.params` file from the MSA with [plmc](https://github.com/debbiemarkslab/plmc).

The pytest suite does not need the LFS files. The CLI smoke-test scripts skip their
PLMC-based runs when only the pointer files are present. GREMLIN (`pypef param_inference`
on the `.a2m` MSA) needs no LFS files.

## Tests and lint

Run what CI runs (see [.github/workflows/ci.yml](.github/workflows/ci.yml)):

```bash
# lint: CI fails only on syntax errors and undefined names
flake8 ./pypef --count --select=E9,F63,F7,F82 --show-source --statistics

# main suite, against the source tree
export PYTHONPATH="$PWD"
python -m pytest tests/ -m "not (pip_specific or requires_gpu or wheel_build)"

# a focused subset while iterating
python -m pytest tests/test_pmpnn_hybrid.py -k torch -x
```

pytest markers (defined in `pyproject.toml`):

- `pip_specific`: runs against the **installed** package. Run it from a neutral directory
  with `--import-mode=importlib` after `pip install .[gui]`, so that `import pypef` does
  not resolve to the source tree.
- `wheel_build`: builds a wheel in a temporary venv and checks its contents.
- `requires_gpu`: not run on CI.
- `gui_slow`: hours-long GUI end-to-end runs with PLMs. Opt-in only (`-m gui_slow`).

To run the whole CI matrix locally in isolated conda envs, use
[scripts/CI/run_ci_locally.sh](scripts/CI/run_ci_locally.sh) (`-p 3.13 -s main -- -k hybrid -x`).

CLI end-to-end smoke tests: [scripts/CLI/run_cli_tests_win.ps1](scripts/CLI/run_cli_tests_win.ps1)
and [scripts/CLI/run_cli_tests_linux.sh](scripts/CLI/run_cli_tests_linux.sh). They recreate a
conda env named `pypef` and take many hours (GPU recommended). Don't start them unless asked.
PLMC-based steps are skipped when the git-lfs `.params` files are only pointer files or
not available (see [git-lfs files](#git-lfs-files)).

## Quick CLI checks

A fast end-to-end check after changing `ml`, `hybrid`, `dca`, `plm` or `gaussian_process`
code, using the small ANEH set (37 variants; `LS.fasl` 28 / `TS.fasl` 9). PyPEF writes its
outputs (`Pickles/`, `Model_Results.txt`, plots, `CV_performance/`) to the **current
directory**, and `mklsts` overwrites `LS.fasl`/`TS.fasl`. So run the checks in a scratch
copy, never inside `datasets/ANEH/`. Setup (bash):

```bash
mkdir -p /tmp/pypef_aneh && cd /tmp/pypef_aneh
cp <repo>/datasets/ANEH/{Sequence_WT_ANEH.fasta,37_ANEH_variants.csv,ANEH_jhmmer.a2m,AF-Q9UR30-F1-model_v4.pdb,LS.fasl,TS.fasl,37_ANEH_variants_prediction_set.fasta} .
export TQDM_DISABLE=1 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
pypef() { python <repo>/run.py "$@"; }   # source-tree run; skip if `pypef` is installed
W="--wt Sequence_WT_ANEH.fasta --pdb AF-Q9UR30-F1-model_v4.pdb"
```

Use a function, not an alias: non-interactive shells don't expand aliases. If each command
runs in a fresh shell, repeat the `cd`, `export`, function and `W=` lines in each call.

Rough times in the table were measured with a CUDA GPU and models already in the Hugging
Face cache. The first PLM run downloads the models. On CPU, the PLM runs take much longer.

**ML and DCA (seconds each):**

| Command | Checks |
|---------|--------|
| `pypef mklsts -w Sequence_WT_ANEH.fasta -i 37_ANEH_variants.csv` | learning/test split |
| `pypef ml -e onehot -l LS.fasl -t TS.fasl --regressor pls` | ML training (writes `Pickles/ONEHOT`) |
| `pypef ml -e onehot -m ONEHOT -t TS.fasl` | load model + test |
| `pypef ml -e onehot -m ONEHOT -p 37_ANEH_variants_prediction_set.fasta` | load model + predict |
| `pypef param_inference --msa ANEH_jhmmer.a2m -w Sequence_WT_ANEH.fasta --opt_iter 100` | GREMLIN inference (~30 s, writes `Pickles/GREMLIN`) |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN` | DCA hybrid (expect Spearman ≈ 0.85) |
| `pypef hybrid -m HYBRIDGREMLIN -t TS.fasl --params GREMLIN` | load hybrid model + test |

**PLM and PLM+DCA hybrids (need `Pickles/GREMLIN` from above):**

| Command | Checks | ~Time (GPU) |
|---------|--------|-------------|
| `pypef hybrid --ts TS.fasl --plm esm --wt Sequence_WT_ANEH.fasta` | PLM zero-shot only | 10 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm` | DCA+ESM hybrid (default weight tuning) | 15 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm --lora` | ESM LoRA fine-tuning | 1 min |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm prosst $W --lora` | ProSST (structure) LoRA | 40 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm $W --gauss_opt --seed 42` | GP on PLM embeddings | 15 s |
| `pypef hybrid -l LS.fasl -t TS.fasl --params GREMLIN --plm esm+prosst $W --gauss_opt --gauss_comb` | combined GP over two PLMs | 25 s |

Every command must exit with code 0. With only 9 test variants the Spearman values are
noisy. Use them to spot breakage (NaN, values near 0 where they used to be high), not to
judge model quality. Hybrid training (`-l`) needs DCA parameters (`--params`). Only
`--ts`/`--ps` runs work with a PLM alone. PLM-only hybrid training is a known limitation,
planned for a future version: don't treat the "No provided model. Specify a model for
DCA-based encoding." error as a bug, and don't work around it unless asked.

## Reproducibility

Several tests compare seeded runs or check golden values such as Spearman rho. CI sets:

```
PYTHONHASHSEED=42  CUBLAS_WORKSPACE_CONFIG=:4096:8  TQDM_DISABLE=1
```

Set them as well when you reproduce a CI failure. If a change intentionally moves model
performance, update the golden value in the test and say so in the commit message. Don't
loosen tolerances to make a test pass.

`mklsts` splits are seeded: `--ls_proportion`, `--numrnd` and the five-fold `--random`
splits all follow `--seed` (default 42), so repeated runs give identical LS/TS files.

On a GPU, identical results are only expected within one environment. ProSST's structure
quantizer is `torch.compile`d, so its numerics depend on the Triton version: Triton 3.10
flips the default of `TRITON_DEFAULT_FP_FUSION` from enabled to disabled. The Dockerfile
pins `TRITON_DEFAULT_FP_FUSION=1`; set it for GPU runs outside the container too when you
compare Spearman values across machines or torch versions.

## Conventions

- Every PyPEF module (other than `__init__.py`; vendored code is exempt) starts with the header:
  ```python
  # PyPEF - Pythonic Protein Engineering Framework
  # https://github.com/niklases/PyPEF
  ```
- Use `logging` (`logger = logging.getLogger('pypef.<module>')`), not `print`, for
  diagnostics. Progress bars use `tqdm` and must respect `TQDM_DISABLE`.
- The code must keep working on both Windows and Linux. Use `os.path` / `pathlib`, not
  hard-coded separators. Parallel code (`pathos`, `ml/parallelization.py`) also has to
  work under Windows' spawn start method.
- GPU is optional everywhere: fall back to CPU when CUDA is unavailable.
- Trained models are pickled and written to `Pickles/` in the current working directory.
  PLM/LoRA training keeps its best weights in memory and writes no `model_saves/`
  checkpoints (`tests/test_plm_train.py`). Keep
  `hybrid_model.slim_hybrid_model_for_pickle` / `save_model_to_dict_pickle` backward
  compatible with how `get_model_and_type` loads models; `tests/test_model_pickles.py`
  covers this.
- When you add a CLI flag, also cover it in the GUI (`pypef/gui/qt_window.py`) if it is
  user-facing, and add it to the CLI smoke-test scripts where it makes sense.
- Bundled third-party code (ProteinMPNN, ProSST, Kermut) keeps its license. See the
  Licenses section of the README.

## Git

- `main` is the default (release) branch. Release builds are triggered by `v*` tags
  (`.github/workflows/release.yml`).
- Don't commit generated outputs: `Pickles/`, `model_saves/`, encoded CSVs, plots,
  ProteinGym downloads, `build/`, `*.egg-info/`, or logs such as `scripts/CLI/log.txt`.
- Don't modify or delete the git-lfs files under `datasets/` unless asked (see
  [git-lfs files](#git-lfs-files)).
