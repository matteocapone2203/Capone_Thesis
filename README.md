# Synthetic fault generation for spacecraft telemetry

This repository holds the scripts of the project, from the dataset pipeline and the segment generator to the composition of synthetic fault windows, the long synthetic telemetry streams with their fault timing layer, and the checks against Simulink. Every Python file of the current version starts with a header that states its purpose, inputs, outputs and usage, and every function and class carries a docstring. Data, caches, segment pools, checkpoints, logs and generated figures are not included; the scripts that produce them are.

## Structure

| Folder | Content |
|---|---|
| `Scripts/Diffusion/` | Segment generator: `ConditionalDiffusionUNet_Unified.py` (final conditional diffusion model, seven classes, NASA and ESA), `ConditionalDiffusionUNet_ProofOfConcept.py` (1-D U-Net and DDIM sampler imported by the other scripts), `DiffusionUNet_ProofOfConcept.py` (preliminary unconditional model), and the evaluation scripts of the earlier pipeline (see below). |
| `Scripts/Simulation/` | Nominal baselines: `StructuredNominalBaseline_V3.py`, `MatlabBaselineLoader_V3.py`, `PhysicalSimulator_V3.py`, `RealNominalBaseline_V3.py`. |
| `Scripts/Utils/` | `common_utils.py`, `common_utils_V3.py`: dataset loading, segment extraction, metrics. |
| `MatchedBackgroundEvaluation/` | `mb_eval.py`: samples the segment pools of the trained generator (six seeds) that every composition reads, and evaluates the earlier compositions. |
| `Composition/` | Composition of the synthetic windows and streams, evaluation, fault timing and Simulink checks (see below). |
| `Pipeline_Dataset/` | Preparation of the real datasets (NASA SMAP/MSL, ESA-ADB Missions 1-3): sliding windows, routing by class, `.npy` export. `README.txt` describes the pipeline. |
| `Simulink_Model/` | Attitude simulator of the satellite (`provapertesi.slx`, `main_tesi.mlx`, `functionsTesi/`, `subsystemsTesi/`) and `ExportBaseline_V3.m`, which writes `MatlabBaseline_Pointing_V3.mat`. |
| `MatlabBaseline_Pointing_V3.mat` | Nominal satellite dynamics exported by `ExportBaseline_V3.m`; read by `Scripts/Simulation` and by the composition. It must stay next to `Scripts/`. |
| `OracleSegmentEvaluation/` | Oracle diagnostics of the fixed-length segment representation (earlier pipeline). |

## Composition

Top-level scripts in use:

| Scripts | Role |
|---|---|
| `adopted.py` | Single entry point of the window composition in use for all seven classes: `pools`, `eval`, `cnn`, `steps`, `simexport`, `simcompare`. |
| `bs_common.py` | Shared paths, real evaluation pool, evaluation protocol and metrics. |
| `cache_pool.py`, `cache_intervals.py` | Cache of the real evaluation pool and of the anomalous intervals. |
| `tc_core.py`, `tc_bank.py`, `tc_eval.py`, `tc_sat.py` | Telemetry acquisition chain: fit on real windows, parameter banks, ESA evaluation, background from the satellite dynamics. |
| `nasa_eval.py`, `exp7_nasa_outside.py`, `exp29_nasa_injection.py` | NASA composition at native resolution with the outside part paired from real windows, and its Simulink injection. |
| `exp13_finetune.py`, `exp19_finetune2.py` | Adversarial fine-tuning of the segment generator; the Erratic_Behavior segments in use come from the second script. |
| `exp10_noise.py`, `exp12_params.py`, `exp22_edges.py`, `exp6_junction.py`, `exp20_injection.py` | Resampled chain noise, generated chain parameters, edge-preserving stretch, junction of segment and background, fault injection. |
| `exp5_xai.py`, `exp14_downstream.py`, `exp18_retrain.py`, `exp33_simcheck.py`, `exp44_heldout_generator.py` | CNN discriminator with saliency, downstream detection test, generator retraining, Simulink check of the configuration, generator retrained without the test channels. |

Subfolders (one study each; every subfolder has scripts only):

| Subfolder | Content |
|---|---|
| `dataset_analysis/` | Event counts, time-varying fault rate and cross-channel structure of ESA and NASA. |
| `new_datasets_analysis/` | Classification and analysis of the datasets of other sectors (MATLAB converters for parquet files included). |
| `longrun/` | Event layer and continuous streams over the long Simulink runs. |
| `simulink/` | MATLAB builders and runners of the acquisition chain and fault injection models, the long nominal runs, and copies of the satellite model (`sat_model/`). |
| `hybrid/` | Incident onset process (Weibull base, Hawkes excitation, telecommand gain) and incident layer. |
| `timing_model/` | Incident tables, propagation, Hawkes reference and neural point processes used as comparison. |
| `generated_marks/` | Hierarchical marks generated from scratch (groups, delays, durations, channels). |
| `generated_stream/` | Timing plans in source-channel samples, streams, frozen timing layer (`adopted_timing.py`). |
| `background_chain/` | Corrections of the stream background (down-toggle sign, quantizer grid, shaping filter) and their Simulink checks. |
| `improve_data/` | Slow-part gain, toggle level and the variants that were tested and not kept, with their Simulink checks. |
| `frozen_generator/` | `generate_frozen.py`: single command that regenerates the mission 1 long streams. |
| `three_datasets/` | Timing layer applied to the three datasets. |
| `apriori_timing/` | Fault timing for an unseen mission from other datasets, and its calibration with the first events. |
| `diffusion_timing/` | Joint diffusion model of incident timing and marks, and the statistical layer it is compared with. |
| `conditioned_shapes/`, `shape_catalog/`, `cross_domain/` | Shape studies: one generator fed by the timing plan, classical shape per window, retraining with segments of other sectors. |
| `simulink_slews/` | Commanded slews at telecommand times. |

## Earlier pipeline

These scripts come from the previous version of the repository and are kept for reference; the order of execution below does not use them.

| Location | Content |
|---|---|
| `Scripts/GAN/`, `Scripts/VAE/` | Comparison architectures: GAN, WGAN-GP, TimeGAN, VAE, TimeVAE. |
| `Scripts/XAI/` | Explainability analysis of the first models. |
| `Scripts/Diffusion/` | `Diffusion_ProofOfConcept.py`, `ConditionalDiffusionUNet_ProofOfConcept_V3.py` (segment model on the NASA classes only), `regenerate_official_outputs.py`, `EvaluateFinalModel.py`, `EvaluateComparisonModels.py`, `ComputeV3_StableMetrics.py`, `TestV3_TSTR_HighNSynth.py`. |
| `Composition/` | `bs_config.py`, `bs_registry.py`, `bs_run.py`, `tc_generate.py`, `tc_modes.py`, `nasa_native_train.py`, `nasa_memo.py`, `heldout_mb.py`, `mag_study.py`, `compare_new_vs_old.py`, `exp1_eval.py`, `exp8_peephole.py`, `exp9_texture.py`, `exp11_native_grid.py`, `exp15_simulink_set.py`, `exp16_guidance_final.py`, `gen_guidance.py`, `sim_validate.py`, `sim_validate_sat.py`, `sim_matlab_check.py`, `fig_exp5.py`, `figures_*.py`, `tests/`. |
| `MatchedBackgroundEvaluation/` | `mb_analyze.py`, `mb_figure.py`. |

## Expected data layout (not included)

| Item | Expected location |
|---|---|
| Original and windowed datasets | `TESI_DATASET_ROOT` (ESA-Mission1, -Mission2, -Mission3, Dataset_AI, Dataset_AI_M2, Dataset_AI_M3, data/train, data/test, Dataset_SMAP_MSL) |
| Datasets of other sectors | `TESI_EXTERNAL_ROOT` |
| Generator checkpoint | `Scripts/Diffusion/ConditionalDiffusionUNet_Unified.pth` |
| Segment pools of the generator | `MatchedBackgroundEvaluation/pools/` |
| Real pool, intervals and chain banks | `Composition/cache/` (`pool.npy`, `pool_meta.csv`, `intervals.npy`, `segments.npy`, `bank_<class>_v5.csv`) |
| Fine-tuned pools | `Composition/cache/ft19pools/winr/` |
| Long Simulink runs | `Composition/longrun/` (`day_seed1.mat`, `day_seed2.mat`, `day_seed3.mat`) |

## Configuration

| Variable | Meaning | Fallback |
|---|---|---|
| `TESI_STUDY_ROOT` | Root of `Composition/` (used by the scripts in the subfolders) | `Composition/`, located from the path of the script |
| `TESI_DATASET_ROOT` | ESA and NASA datasets | the local dataset folder written in each script |
| `TESI_EXTERNAL_ROOT` | Datasets of other sectors | the local folder written in each script |

All other paths are relative to the location of each script, so the folder structure has to be kept. The PowerShell launchers define `$studyRoot` at the top; the MATLAB scripts read `TESI_STUDY_ROOT` and otherwise run from their own folder.

Python packages: numpy, scipy, pandas, scikit-learn, torch, matplotlib, pyarrow, pyreadr. Simulink models need MATLAB with Simulink and Aerospace Blockset.

## Order of execution

1. Train the segment generator, from `Scripts/Diffusion` (about 8.5 hours on a 4 GB GPU):

       python -u ConditionalDiffusionUNet_Unified.py --seg-len 250 --epochs 800 --esa-max-per-class 2500 --out-dir MultiMission_ModeAware --mode-aware-classes Comm_Gaps --class-guidance Comm_Gaps=1.0

2. Sample the segment pools: `python MatchedBackgroundEvaluation/mb_eval.py`.
3. From `Composition/`: `python cache_pool.py`, `python cache_intervals.py`, then `python tc_bank.py` (chain parameter banks).
4. Fine-tuned pools for Erratic_Behavior (the run starts from the trained generator): `python exp19_finetune2.py train winr`, then `selpools winr`, `select winr`, `pools winr`.
5. Window composition: `python adopted.py pools`, `python adopted.py eval`, `python adopted.py cnn`.
6. Long Simulink runs, in MATLAB: `run_long_nominal_seeded(15, seed, 'day_seedN.mat')` from `Composition/simulink/` with seeds 1, 2 and 3 (15 orbits, about 110 minutes each).
7. Long streams with the frozen timing layer: `python generated_stream/adopted_timing.py verify`, then `python frozen_generator/generate_frozen.py` (see its header for splits, draws and days; `check` compares against the stored streams).

The single studies read the same caches and pools. GPU jobs and MATLAB jobs are meant to run one at a time.

## Simulink

The models in `Composition/simulink/` and in the study subfolders are copies; the original satellite model in `Simulink_Model/` is never modified. Simulations call `sim()` on the copy with the variables in the base workspace and close the model with `close_system(model, 0)`. One window simulation takes about 12 to 13 minutes and one day run about 110 minutes. Every change to the generation is checked by replaying the Python output through the Simulink acquisition chain; the scripts named `simcheck_*` and `sim*compare*` hold those checks.
