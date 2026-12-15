# Training with Angle Noise: PPO Robustness in CartPole

Author: Zirui Wu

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

## 4. Installation

Recorded Python version: 3.13.18

Create a fresh Python environment and install the dependencies:

    python -m pip install -r requirements.txt

The recorded package versions are provided in requirements.txt and environment/software_versions.json.

Internet access is required to retrieve the pinned CleanRL source.

No previous training results, external datasets or pretrained checkpoints are required.

## 5. Running the Experiment

From the extracted project directory, run:

    python scripts/run_all.py

The scripts execute the experimental stages in numerical order.

Use a fresh working directory to reproduce the experiment from scratch.

The generated experiment directory is named PPO_CartPole.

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

Three separate noiseless runs are used for baseline learning curves.
The main experiment contains 25 training runs.

## 9. Evaluation Protocol

### Initial evaluation

- Four training conditions.
- Three training seeds per condition.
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
Failure is recorded when the environment terminates an episode rather than reaching the time limit.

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

## 13. Figures and Tables

| Output | Description |
|---|---|
| Figure 1 | Observation errors |
| Figure 2 | Experimental design |
| Figure 3 | Baseline learning curves |
| Figure 4 | Noise transfer |
| Figure 5 | Paired AUC differences |
| Figure 6 | Pole-angle deviation |
| Figure 7 | Action switching |
| Figure 8 | Failure rate |
| Table 1 | Paired AUC results |
| Table 2 | Error-regime contrasts |

Figures are available in PDF and PNG formats.
Numerical results are provided as CSV files.
Figure 1 is an illustrative simulation of observation errors.
Figure 2 summarises the experimental design.
Figures 3 to 8 are generated from the experimental records.

## 14. Computational Requirements

Training wall-clock time: 1.411 hours.

Evaluation wall-clock time: 0.072 hours.

Combined measured time: 1.483 hours.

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
- scripts/: Experiment and analysis scripts.
- src/: Original CleanRL implementation.
- requirements.txt: Software dependencies.
- experiment_record.json: Experimental stages and purposes.
- manifest.json: File checksums.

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

I used ChatGPT (OpenAI, https://chatgpt.com/) to help find some of the references, reorganise the report, correct grammatical errors, refine the wording, and translate parts of the text. I also used it to format Table 1 from the archived results and to help assemble the supplementary archive.
