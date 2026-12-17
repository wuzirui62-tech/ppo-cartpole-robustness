# Training with Angle Noise: PPO Robustness in CartPole

Author: Zirui Wu

[Project repository](https://github.com/wuzirui62-tech/ppo-cartpole-robustness) · [Experiment snapshot `c789a21`](https://github.com/wuzirui62-tech/ppo-cartpole-robustness/tree/c789a21b5f5bdd20dfd7c536537c5286d1f59a55)

The experimental code and recorded results are archived at `c789a21`. This supplementary package retains the same training and evaluation scripts, configuration, raw logs and numerical results. It adds a separate route for rebuilding the figures and both formatted tables without retraining. For that route, use this package, which includes `requirements-analysis.txt` and `scripts/rebuild.py`. Those additions are not in the earlier snapshot.

To verify the paper from the saved runs, start at [Section 4](#4-rebuild-from-the-archived-observations). To train new policies, use [Section 5](#5-train-and-evaluate-from-scratch).

## 1. Research Question

Does training PPO with independent Gaussian noise in the pole-angle observation improve robustness to independent noise and persistent bias at evaluation?

The experiment also examines whether matching the temporal structure of training and evaluation errors improves performance.

## 2. Source Papers and Implementation

Schulman et al. (2017). Proximal Policy Optimization Algorithms.

https://arxiv.org/abs/1707.06347

Huang et al. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms.

https://www.jmlr.org/papers/v23/21-1342.html

Source repository: https://github.com/vwxyzjn/cleanrl

Source commit: fe8d8a03c41a7ef5b523e2e354bd01c363e786bb

Source SHA-256: d8dfbb7ac0b21e747b77d6e6673e566db4d6cdacc83bcebcd19cf87ad0e459ae

Source file: https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo.py

## 3. Implementation and Experimental Contribution

The original CleanRL PPO source file is retained without modification.

The inherited implementation provides the actor and critic networks, policy optimisation, advantage estimation and PPO training procedure.

The experimental extension includes:

- Pole-angle observation perturbations.
- Independent Gaussian noise during training.
- Persistent observation bias as an additional training control.
- Seed-matched policy comparisons.
- Independent and persistent evaluation errors.
- Normalised AUC and paired statistical comparisons.
- Pole-angle, action-switching and termination analysis.

The perturbations affect only the observed pole angle. The simulator dynamics, true state transitions and reward rules are unchanged.

## 4. Rebuild from the archived observations

Run commands from the directory that contains this README. The archive contains the recorded experiment, including training returns and individual evaluation episodes. Rebuilding the paper does not require training, model weights, Google Drive or a GPU.

Use a fresh Python environment. The following commands use Python 3.12 and the analysis package versions used to verify the rebuild. On Windows, activate the environment with `.venv-rebuild\Scripts\activate` instead of the second command.

    python -m venv .venv-rebuild
    source .venv-rebuild/bin/activate
    python -m pip install -r requirements-analysis.txt
    python scripts/rebuild.py --check

The script reads `configs/experiment_config.json` and `results/raw/`. It verifies the training metadata, the evaluation grid and agreement at zero test error. It recalculates the 16 archived numerical CSVs and compares them with `results/derived/` using absolute and relative tolerances of 1e-10. It also produces pooled behavioural summaries and counts by failure cause. The original files are left in place.

Look for **Verified 16 archived CSV files** and the two output paths. Rebuilt tables and figures are in `rebuilt/figures/` (PDF and PNG); recalculated CSVs are in `rebuilt/results/derived/`. Section 13 lists the inputs to each display. A mismatch interrupts the run. No network connection is needed after the analysis packages are installed.

To rebuild directly from the raw logs without comparing against archived summaries, omit `--check`. An alternative output directory can be selected with `--out DIRECTORY`. Figure 1 illustrates the noise model with a fixed random seed. Figure 2 summarises the recorded study design.

## 5. Train and evaluate from scratch

This is a separate route for repeating the actual experiment. The original training environment used Python 3.13.18 on Linux with CPU PyTorch. Start in a fresh shell in the extracted project directory. Select Python 3.13 for the commands below. Use a separate environment from Section 4.

    python -m venv .venv-train
    source .venv-train/bin/activate
    python -m pip install -r requirements.txt
    MPLBACKEND=Agg python scripts/run_all.py
    python scripts/rebuild.py --root PPO_CartPole

The first script runs the pilot, three baseline runs, five training conditions and both evaluations in order. It downloads CleanRL at the pinned commit and verifies the source hash; internet access is required. CartPole-v1 is part of Gymnasium. No external dataset, saved logs or pretrained model is required. Seeds, budgets and evaluation levels are in Sections 7–9. To repeat from zero, start in a directory without an existing `PPO_CartPole` run. Completed runs may otherwise be reused.

If `/content` exists (as in Colab), the output directory is `/content/PPO_CartPole`. In that case use `python scripts/rebuild.py --root /content/PPO_CartPole` as the final command and start with a fresh runtime for a new experiment.

Block 7 produces the original analysis outputs and a preview of Table 1. Use the final command for the formatted versions of both tables. The final command applies the paper layout to the new logs under `PPO_CartPole/rebuilt/`. It does not compare a new experiment with the original data: numerical variation is possible across software versions and hardware. The paper reports the archived runs, not a new training run.

## 6. Experimental Stages

| Block | Description |
|---|---|
| 1 | Environment configuration and source verification |
| 2 | Pilot training and logging checks |
| 3 | Noiseless baseline reproduction |
| 4 | Main training and additional control |
| 5 | Initial noise evaluation |
| 6 | Extended evaluation and policy behaviour |
| 7 | Statistical analysis and figure generation |

## 7. Training Configuration

| Parameter | Value |
|---|---|
| Environment | CartPole-v1 |
| Algorithm | PPO |
| Device | CPU |
| Training steps per policy | 500,224 |
| Parallel environments | 4 |
| Rollout length | 128 |
| Batch size | 512 |
| Minibatch size | 128 |
| Initial learning rate | 0.00025 |
| Learning rate annealing | Enabled |
| Discount factor | 0.99 |
| GAE lambda | 0.95 |
| PPO clipping coefficient | 0.2 |
| Update epochs | 4 |
| Entropy coefficient | 0.01 |
| Value loss coefficient | 0.5 |
| Maximum gradient norm | 0.5 |
| Hidden layers | 64, 64 |
| Activation | Tanh |

The complete experimental configuration is available in configs/experiment_config.json.
Effective training arguments are recorded in the metadata of each run.

## 8. Experimental Conditions

| Training condition | SD (rad) | Seeds |
|---|---:|---:|
| No observation noise | 0.00 | 5 |
| Independent noise | 0.01 | 5 |
| Independent noise | 0.02 | 5 |
| Independent noise | 0.04 | 5 |
| Persistent bias | 0.02 | 5 |

Training seeds: 1, 2, 3, 4 and 5.

The three baseline runs use seeds 1, 2 and 3. Their return logs match the main noiseless runs for the same seeds, so they are not additional independent replicates.
The main experiment contains 25 training runs.

## 9. Evaluation Protocol

### Initial evaluation

- Noiseless and independent-noise training (0.01, 0.02, 0.04 rad).
- Training seeds 1, 2 and 3. Test noise is independent.
- Test SDs: 0, 0.01, 0.02, 0.04 and 0.08 rad.
- Thirty episodes per combination.
- Evaluation seeds: 10000 to 10029.
- Total: 1,800 episodes.

### Extended evaluation

- Five training conditions.
- Five training seeds per condition.
- Independent noise and persistent bias.
- Test SDs: 0, 0.08, 0.12, 0.20, 0.30 and 0.45 rad.
- Sixty episodes per combination.
- Evaluation seeds: 20000 to 20059.
- Total: 18,000 episodes.

Evaluation uses greedy action selection and matched evaluation seeds.
Independent errors are resampled at each step.
Persistent errors are sampled once per episode.

## 10. Statistical Analysis

Mean episode return is calculated separately for each trained policy and test condition.

Normalised AUC is computed using trapezoidal integration over the tested error range and division by 0.45 rad.

Each noise-trained policy is compared with the noiseless policy trained using the same random seed.

The additional control compares persistent-bias training against independent-noise training at 0.02 rad.

The analysis reports sample standard deviations, paired 95% t confidence intervals and leave-one-seed-out sensitivity.

The independent statistical units are training seeds rather than individual evaluation episodes.

Confidence intervals are descriptive. The limited number of training seeds restricts statistical precision.

## 11. Behavioural Measures

- Mean absolute true pole angle.
- Maximum absolute true pole angle.
- Action switching rate.
- Episode failure rate.
- Episode termination cause.

Pole-angle measurements use the true simulator observation before each action.
The action switching rate is the proportion of consecutive actions that differ.
A physical termination counts as a failure even at step 500. Truncation at the time limit alone is not a failure.

## 12. Results and File Mapping

| Output | Location |
|---|---|
| Pilot experiment | results/raw/pilot/ |
| Baseline training records | results/raw/baseline_reproduction/ |
| Initial evaluation | results/raw/initial_evaluation/ |
| Extended evaluation | results/raw/extended_evaluation/ |
| Training summary | results/derived/training_summary.csv |
| Baseline summary | results/derived/baseline_summary.csv |
| Initial summary | results/derived/initial_summary.csv |
| Extended summary | results/derived/extended_summary.csv |
| Normalised AUC | results/derived/normalised_auc.csv |
| Paired differences | results/derived/table_1_paired_auc.csv |
| Error contrasts | results/derived/table_2_error_contrasts.csv |
| Sensitivity analysis | results/derived/leave_one_seed_out.csv |
| Additional control | results/derived/matched_training_control.csv |
| Termination analysis | results/derived/termination_summary.csv |

## 13. Reproduce the paper figures and tables

Run `python scripts/rebuild.py --check` once as in Section 4. All names in the last column are relative to `rebuilt/figures/`, with both `.pdf` and `.png` extensions. CSV names refer to the recalculated files under `rebuilt/results/derived/`.

| Paper | Input and operation | File stem |
|---|---|---|
| Fig. 1 | Gaussian illustration at 0.08 rad, seed 42, 100 steps; same first draw | `figure_1_observation_errors` |
| Fig. 2 | Counts from baseline curves, the main training summary and both episode files | `figure_2_experiment_design` |
| Fig. 3 | Baseline training logs → `baseline_learning_curves.csv`; trailing 20 completed episodes per seed | `figure_3_baseline` |
| Fig. 4 | Extended episodes → `extended_summary.csv`; episode return by test SD | `figure_4_noise_transfer` |
| Fig. 5 | Seed AUC differences from `table_1_paired_auc.csv`; four contrasts with noiseless training | `figure_5_paired_auc` |
| Fig. 6 | `extended_summary.csv`; mean absolute true angle before the action | `figure_6_pole_angle` |
| Fig. 7 | `extended_summary.csv`; fraction of successive action pairs that change | `figure_7_action_switching` |
| Fig. 8 | `extended_summary.csv`; fraction of episodes ending in physical failure | `figure_8_failure_rate` |
| Table 1 | `table_1_paired_auc.csv`; paired AUC differences by test process | `table_1_paired_auc` |
| Table 2 | `table_2_error_contrasts.csv`; paired difference under bias minus paired difference under independent noise | `table_2_error_contrasts` |

In Figs. 4 and 6–8, each point is a mean of five policy means. Each policy mean uses 60 episodes. Error bars show one sample SD across training seeds. Fig. 5 instead shows paired 95% t intervals (four degrees of freedom). In both tables, “Gains” counts strictly positive seed differences. Figures 7 and 8 show fractions; multiply by 100 to obtain percentages. Intervals are descriptive, without adjustment for multiple comparisons.

For the pooled values in the paper, see `pooled_behaviour.csv`: average the five training conditions within each seed before taking the mean and sample SD across seeds. `failure_counts.csv` groups termination causes by test process and SD. For individual episodes use `extended_episodes.csv`, filtering `score == 500` and `failure == 1` for failures at the time limit. The additional initial evaluation plot in the archive comes from Block 5 and is not one of the eight numbered figures.

The original figures and the PNGs of both paper tables are in `figures/`. The table PDFs are vector renderings of the same data. The rebuild uses Caladea if installed, otherwise STIX General. Font rendering and small layout details can vary across machines; the numerical comparisons use the unrounded CSVs.

## 14. Computational Requirements

The recorded experiment ran on a Google Colab CPU runtime (Intel Xeon at 2.20 GHz, two logical CPUs, one PyTorch thread). No GPU was used.

Training wall-clock time: 1.411 hours.

Evaluation wall-clock time: 0.072 hours.

Combined measured time: 1.483 hours, excluding installation and plotting. This is the expected time for a full rerun on comparable hardware, not for a rebuild from saved data.

Total training steps including the pilot: 14,016,512.

Hardware information is recorded in environment/hardware.json.
Individual training and evaluation times are recorded in the environment directory.

## 15. Directory Structure

- configs/: Experimental parameters.
- environment/: Hardware, software and computational records.
- figures/: Generated figures and formatted tables.
- licenses/: Third-party licence.
- results/raw/: Original training and evaluation records.
- results/derived/: Aggregated results and statistical analysis.
- scripts/: `run_all.py` and Blocks 1–7 run the original experiment. `rebuild.py` computes statistics from the logs, `paper_figures.py` draws the plots and `report_tables.py` formats the two tables.
- src/: Original CleanRL implementation.
- requirements.txt: Software versions for full training and evaluation.
- requirements-analysis.txt: Dependencies for the rebuild without training.
- experiment_record.json: Experimental stages and purposes.
- manifest.json: SHA-256 checksums of all other files in this package.

## 16. Reproducibility and Limitations

Training and evaluation seeds are fixed.
The training budget is matched across the main conditions.
Numerical results may differ across hardware and software environments.

The experiment is restricted to CartPole-v1 and pole-angle observation errors.
The reported results should not be interpreted as evidence of general robustness across all reinforcement learning environments.

Model checkpoints are excluded from the archive and regenerated during training.

## 17. Licence and Attribution

The original CleanRL implementation is distributed under its original licence.
The licence is included in licenses/CleanRL_LICENSE.txt.
Source attribution is provided in LICENSES.md.

## 18. Acknowledgements

I used ChatGPT (OpenAI, https://chatgpt.com/) to check the report for missing content and grammatical errors, translate parts of the text, and assist with organising and packaging the supplementary materials. I also used ChatGPT to generate the README file.
