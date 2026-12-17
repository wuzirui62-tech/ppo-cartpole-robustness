import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from report_tables import render as render_tables


GROUPS = {
    "clean": ("clean", 0.00),
    "iid01": ("iid", 0.01),
    "iid02": ("iid", 0.02),
    "iid04": ("iid", 0.04),
    "bias02": ("bias", 0.02)
}

LABELS = {
    "clean": "No noise",
    "iid01": "IID 0.01",
    "iid02": "IID 0.02",
    "iid04": "IID 0.04",
    "bias02": "Bias 0.02"
}

COLORS = {
    "clean": "#264653",
    "iid01": "#E9A23B",
    "iid02": "#219E78",
    "iid04": "#D9534F",
    "bias02": "#8055B5"
}

MODE_LABELS = {
    "iid": "Independent noise",
    "bias": "Persistent bias"
}

INITIAL_GROUPS = ["clean", "iid01", "iid02", "iid04"]


def render(derived, figures):
    matplotlib.rcdefaults()
    figures.mkdir(parents=True, exist_ok=True)

    def save_figure(fig, name):
        fig.savefig(figures / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(figures / f"{name}.pdf", bbox_inches="tight",
                    metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)

    curves = pd.read_csv(derived / "baseline_learning_curves.csv")
    training = pd.read_csv(derived / "training_summary.csv")
    initial_summary = pd.read_csv(derived / "initial_summary.csv")
    extended_summary = pd.read_csv(derived / "extended_summary.csv")
    pairs = pd.read_csv(derived / "table_1_paired_auc.csv")
    initial_n = len(pd.read_csv(derived / "initial_episodes.csv", usecols=["score"]))
    extended_n = len(pd.read_csv(derived / "extended_episodes.csv", usecols=["score"]))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for seed, data in curves.groupby("seed"):
        ax.plot(data.global_step, data.moving_average, linewidth=1.1, label=f"Seed {seed}")

    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Training return (20-episode moving average)")
    ax.set_title("PPO Baseline Learning Curves")
    ax.set_ylim(0, 520)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    save_figure(fig, "figure_3_baseline")

    fig, ax = plt.subplots(figsize=(7, 4))

    for group in INITIAL_GROUPS:

        subset = initial_summary[
            initial_summary.group == group
        ]

        ax.errorbar(
            subset.sd,
            subset.mean_return,
            yerr=subset.sample_sd,
            label=LABELS[group],
            color=COLORS[group],
            marker="o",
            capsize=3,
            linewidth=1.5
        )

    ax.set_xlabel("Test noise SD (rad)")
    ax.set_ylabel("Mean episode return")
    ax.set_title("Initial Noise Evaluation")
    ax.set_ylim(0, 520)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    save_figure(fig, "initial_noise_evaluation")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 120
    })

    rng = np.random.default_rng(42)

    steps = np.arange(100)
    noise_example = rng.normal(0, 0.08, len(steps))
    bias_example = np.full(len(steps), noise_example[0])

    fig, axes = plt.subplots(
        1, 2,
        figsize=(8, 3),
        sharey=True
    )

    for ax, values, title, colour in [
        (axes[0], noise_example, "Independent noise", "#2878B5"),
        (axes[1], bias_example, "Persistent bias", "#D9534F")
    ]:

        ax.plot(steps, values, color=colour, linewidth=1.3)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.7)
        ax.set_title(title)
        ax.set_xlabel("Environment step")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Observation error (rad)")

    fig.tight_layout()

    save_figure(fig, "figure_1_observation_errors")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def diagram_box(x, y, text, colour):
        ax.text(
            x, y, text,
            ha="center",
            va="center",
            fontsize=10,
            bbox={
                "boxstyle": "round,pad=0.65",
                "facecolor": colour,
                "edgecolor": "#486581",
                "linewidth": 1.1
            }
        )

    def diagram_arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->",
                "color": "#486581",
                "linewidth": 1.3
            }
        )

    diagram_box(
        0.5, 0.91,
        "CleanRL PPO on CartPole-v1",
        "#E7EFF8"
    )

    diagram_box(
        0.19, 0.65,
        f"Baseline reproduction\n{curves.seed.nunique()} noiseless runs",
        "#E7EFF8"
    )

    diagram_box(
        0.68, 0.65,
        f"Main training\n{training.group.nunique()} conditions x {training.seed.nunique()} seeds",
        "#E1F3EB"
    )

    diagram_box(
        0.19, 0.35,
        "Training curves\n20-episode moving average",
        "#E7EFF8"
    )

    diagram_box(
        0.51, 0.35,
        f"Initial evaluation\n{initial_n:,} episodes",
        "#E1F3EB"
    )

    diagram_box(
        0.84, 0.35,
        f"Extended evaluation\n{extended_n:,} episodes",
        "#E1F3EB"
    )

    diagram_box(
        0.68, 0.09,
        "Paired AUC and policy behaviour",
        "#FFF0D7"
    )

    diagram_arrow(0.45, 0.85, 0.19, 0.74)
    diagram_arrow(0.55, 0.85, 0.68, 0.74)
    diagram_arrow(0.19, 0.56, 0.19, 0.44)
    diagram_arrow(0.64, 0.56, 0.51, 0.44)
    diagram_arrow(0.72, 0.56, 0.84, 0.44)
    diagram_arrow(0.84, 0.26, 0.72, 0.15)

    fig.tight_layout()

    save_figure(fig, "figure_2_experiment_design")

    def plot_metric(metric, ylabel, filename, limits=None):

        fig, axes = plt.subplots(
            1, 2,
            figsize=(9, 3.8),
            sharey=True
        )

        for ax, mode in zip(axes, ["iid", "bias"]):

            for group in GROUPS:

                subset = extended_summary[
                    (extended_summary.group == group)
                    & (extended_summary["mode"] == mode)
                ].sort_values("sd")

                ax.errorbar(
                    subset.sd,
                    subset[f"{metric}_mean"],
                    yerr=subset[f"{metric}_std"],
                    label=LABELS[group],
                    color=COLORS[group],
                    marker="o",
                    markersize=4,
                    linewidth=1.3,
                    capsize=2.5
                )

            ax.set_title(MODE_LABELS[mode])
            ax.set_xlabel("Test error SD (rad)")
            ax.grid(alpha=0.2)

            if limits is not None:
                ax.set_ylim(*limits)

        axes[0].set_ylabel(ylabel)

        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=5,
            frameon=False
        )

        fig.tight_layout(rect=[0, 0.1, 1, 1])

        save_figure(fig, filename)


    plot_metric(
        "mean_return",
        "Mean episode return",
        "figure_4_noise_transfer",
        (0, 550)
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4.5),
        sharey=True
    )

    comparison_groups = [
        "iid01", "iid02", "iid04", "bias02"
    ]

    for ax, mode in zip(axes, ["iid", "bias"]):

        mode_data = pairs.loc[pairs.test_error == mode].set_index("comparison")

        for index, group in enumerate(comparison_groups):

            statistics = mode_data.loc[group]
            values = statistics[[f"seed_{n}" for n in range(1, 6)]].to_numpy(dtype=float)

            offsets = np.linspace(-0.14, 0.14, len(values))

            ax.scatter(
                index + offsets,
                values,
                color=COLORS[group],
                s=32,
                alpha=0.8
            )

            ax.errorbar(
                index,
                statistics["mean_delta"],
                yerr=[
                    [statistics["mean_delta"] - statistics["ci_lower"]],
                    [statistics["ci_upper"] - statistics["mean_delta"]]
                ],
                fmt="D",
                color="black",
                markersize=5,
                capsize=4
            )

        ax.axhline(
            0,
            color="grey",
            linestyle="--",
            linewidth=1
        )

        ax.set_xticks(range(len(comparison_groups)))
        ax.set_xticklabels(
            [LABELS[group] for group in comparison_groups],
            rotation=25,
            ha="right"
        )

        ax.set_title(MODE_LABELS[mode])
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Paired normalised AUC difference")

    fig.suptitle("Seed Differences and 95% Confidence Intervals")
    fig.tight_layout()

    save_figure(fig, "figure_5_paired_auc")

    plot_metric(
        "mean_abs_angle",
        "Mean absolute pole angle (rad)",
        "figure_6_pole_angle"
    )

    plot_metric(
        "switch_rate",
        "Action switching rate",
        "figure_7_action_switching"
    )

    plot_metric(
        "failure_rate",
        "Failure rate",
        "figure_8_failure_rate",
        (-0.05, 1.15)
    )

    render_tables(derived, figures)
