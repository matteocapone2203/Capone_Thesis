# Synthetic fault generation for satellite telemetry

This repository holds the scripts of the project, from the dataset pipeline to the composition of the synthetic fault windows and its evaluation. Data, caches, segment pools, checkpoints, logs and generated figures are not included; the scripts that produce them are.

## Structure

| Folder | Content |
|---|---|
| `Pipeline_Dataset/` | Preparation of the real datasets (NASA SMAP/MSL, ESA-ADB Missions 1-3): sliding windows, routing by class, `.npy` export. `README.txt` describes the original pipeline. |
| `Simulink_Model/` | Attitude simulator of the satellite (`provapertesi.slx`, `main_tesi.mlx`, `functionsTesi/`, `subsystemsTesi/`) and `ExportBaseline_V3.m`, which runs the "Simulation Pointing" configuration and writes `MatlabBaseline_Pointing_V3.mat` to this folder. |
| `MatlabBaseline_Pointing_V3.mat` | Nominal satellite dynamics exported by `ExportBaseline_V3.m`; read by `Scripts/Simulation` and by the composition. It must stay next to `Scripts/`. |
| `Scripts/` | Generative models and their evaluation (see below). |
| `MatchedBackgroundEvaluation/` | Evaluation of the composition of the generated segment with a background taken from a matched real window. |
| `OracleSegmentEvaluation/` | Oracle diagnostics of the fixed-length segment representation (real segments in place of generated ones). |
| `Composition/` | Composition of the final synthetic windows (acquisition chain, paired background, fine-tuning), its evaluation and the Simulink models of the acquisition chain and of the fault injection. |

## Scripts

| Folder | Content |
|---|---|
| `Scripts/Utils/` | `common_utils.py`, `common_utils_V3.py`: dataset loading, metrics, shared utilities. |
| `Scripts/Simulation/` | Nominal baselines: `StructuredNominalBaseline_V3.py` (from the Simulink export), `MatlabBaselineLoader_V3.py`, `PhysicalSimulator_V3.py` (parametric approximation), `RealNominalBaseline_V3.py` (fallback on real nominal windows). |
| `Scripts/GAN/`, `Scripts/VAE/` | Comparison architectures: GAN, WGAN-GP, TimeGAN, VAE, TimeVAE. |
| `Scripts/XAI/` | Explainability analysis of the first models. |
| `Scripts/Diffusion/` | Diffusion models and their evaluation. |

In `Scripts/Diffusion/`:

- `Diffusion_ProofOfConcept.py`, `DiffusionUNet_ProofOfConcept.py`: preliminary diffusion models.
- `ConditionalDiffusionUNet_ProofOfConcept.py`: conditional 1-D U-Net and DDIM sampler, imported by the other scripts.
- `ConditionalDiffusionUNet_ProofOfConcept_V3.py`: segment model trained on the NASA classes only.
- `ConditionalDiffusionUNet_Unified.py`: final segment model, NASA and ESA (seven classes, 250-sample segments of 10000-sample windows).
- `regenerate_official_outputs.py`: figures, metrics and `.mat` files from the checkpoint, without training.
- `EvaluateFinalModel.py`: multi-seed evaluation of the final model (`--stage reference | guidance | commgaps | all`); each stage writes a JSON file to `--out-dir`.
- `EvaluateComparisonModels.py`: comparison of the architectures under the protocol of the final model, from their trained weights.
- `ComputeV3_StableMetrics.py`, `TestV3_TSTR_HighNSynth.py`: metrics of the NASA-only segment model.

Training of the final model, from `Scripts/Diffusion` (about 8.5 hours on a 4 GB GPU):

    python -u ConditionalDiffusionUNet_Unified.py --seg-len 250 --epochs 800 --esa-max-per-class 2500 --out-dir MultiMission_ModeAware --mode-aware-classes Comm_Gaps --class-guidance Comm_Gaps=1.0

The checkpoint `ConditionalDiffusionUNet_Unified.pth` is expected in `Scripts/Diffusion` by the scripts of `Composition/`, `MatchedBackgroundEvaluation/` and `OracleSegmentEvaluation/`.

## Composition (`Composition/`)

Every script states its purpose and usage in its header. Main groups:

| Scripts | Role |
|---|---|
| `adopted.py` | Single entry point of the adopted configuration for all seven classes: `pools` (segment pools of the configuration), `eval` (random-forest protocol), `cnn` (CNN discriminator), `steps` (level steps at the interval ends), `simexport` / `simcompare` (Simulink check). |
| `tc_core.py`, `tc_bank.py`, `tc_generate.py`, `tc_eval.py`, `tc_sat.py`, `tc_modes.py` | Telemetry acquisition chain: fit on real windows, parameter bank, generation, evaluation on the ESA classes, background from the satellite dynamics, share of constant/stepwise/oscillating windows. |
| `nasa_eval.py`, `nasa_native_train.py`, `nasa_memo.py` | Composition of the NASA classes at native resolution, native NASA model and its memorization check. |
| `bs_common.py`, `bs_config.py`, `bs_registry.py`, `bs_run.py` | Shared data, evaluation protocol, method registry and cache of the synthetic windows. |
| `cache_pool.py`, `cache_intervals.py` | Cache of the real evaluation pool and of the detected anomalous intervals. |
| `exp*.py` | Single studies: TimeGAN and TimeVAE (`exp1`), XAI of the pipeline (`exp5`, figures `fig_exp5.py`), junction (`exp6`), NASA background (`exp7`), peephole diagnosis (`exp8`), texture (`exp9`), resampled noise (`exp10`), native grid (`exp11`), generated chain parameters (`exp12`), fine-tuning (`exp13`, `exp19`), downstream test (`exp14`), full Simulink set (`exp15`), guidance scales (`exp16`, segments from `gen_guidance.py`), edge-preserving stretch (`exp22`). |
| `heldout_mb.py`, `mag_study.py`, `compare_new_vs_old.py` | Held-out channel evaluation of the earlier compositions, fault magnitude relative to the nominal channel behaviour, comparison of the previous and adopted configurations. |
| `sim_validate.py`, `sim_validate_sat.py`, `sim_matlab_check.py` | Cross-checks of the Simulink chain against the Python chain. |
| `figures_final.py`, `figures_results.py`, `figures_architectures.py` | Result figures, written to `figs/final`. `figures_architectures.py` draws the architecture comparison on Bias, with the GAN also on Spikes (`sample`, then `plot`), from the weights written by the scripts of `Scripts/GAN`, `Scripts/VAE` and `Scripts/Diffusion`, by `exp1_eval.py` and by the whole-window conditional model (see its header). |
| `tests/test_composition.py` | Unit tests: `python -m unittest discover -s tests -v`, run from `Composition/`. |
| `simulink/` | Simulink models of the acquisition chain and of the fault injection (see `simulink/README.md`). |

Order of execution, from `Composition/`:

1. `python cache_pool.py`, then `python cache_intervals.py` (cache of the real pool and of the intervals);
2. `python tc_bank.py` (parameter banks `cache/bank_<class>_v5.csv`);
3. `python ../MatchedBackgroundEvaluation/mb_eval.py` (segment pools of the official checkpoint in `MatchedBackgroundEvaluation/pools`);
4. `python exp19_finetune2.py train winr`, then `selpools`, `select` and `pools` with the argument `winr` (fine-tuned segment model, whose pools are used for Erratic_Behavior);
5. `python adopted.py pools`, then `python adopted.py eval` and `python adopted.py cnn`.

The single studies read the same caches and pools. GPU scripts are meant to run one at a time.

## Evaluations of the earlier pipeline

- `MatchedBackgroundEvaluation/`: `mb_eval.py` (six-seed evaluation of the compositions, also writes the segment pools), `mb_analyze.py` (summary; reads the JSON files of `EvaluateFinalModel.py` from a `FinalModelEvaluation/` folder next to this one), `mb_figure.py` (visual comparison).
- `OracleSegmentEvaluation/`: `oracle_eval.py`, `oracle_official.py`, `oracle_resolution.py` (segment oracle), `eval_interval_noise.py`, `eval_interval_noise_heldout.py` (noise inside the interval), `eval_nasa_whole_window.py` (whole-window NASA composition).

## Configuration

The dataset root is read from `common_utils.DEFAULT_DATASET_ROOT`: the environment variable `DATASET_ROOT`, otherwise a `Datasets/` folder in the repository root (not included).

All other paths are relative to the location of each script, so the folder structure has to be kept as it is. The MATLAB scripts of `Composition/simulink/` run from their own folder.
