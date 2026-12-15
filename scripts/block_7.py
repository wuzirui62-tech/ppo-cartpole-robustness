print("BLOCK 7 - Statistical Analysis and Figures")

MODE_LABELS = {
    "iid": "Independent noise",
    "bias": "Persistent bias"
}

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
    "Baseline reproduction\n3 noiseless runs",
    "#E7EFF8"
)

diagram_box(
    0.68, 0.65,
    "Main training\n5 conditions x 5 seeds",
    "#E1F3EB"
)

diagram_box(
    0.19, 0.35,
    "Training curves\n20-episode moving average",
    "#E7EFF8"
)

diagram_box(
    0.51, 0.35,
    "Initial evaluation\n1,800 episodes",
    "#E1F3EB"
)

diagram_box(
    0.84, 0.35,
    "Extended evaluation\n18,000 episodes",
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

curves = (
    seed_metrics
    .set_index(["group", "seed", "mode", "sd"])
    .mean_return
    .unstack("sd")
    .sort_index(axis=1)
)

assert curves.shape == (50, 6)
assert not curves.isna().any().any()

x_values = curves.columns.to_numpy(dtype=float)
test_range = x_values[-1] - x_values[0]

auc_values = trapezoid(
    curves.to_numpy(),
    x=x_values,
    axis=1
) / test_range

auc = pd.Series(
    auc_values,
    index=curves.index,
    name="normalised_auc"
)

auc.reset_index().to_csv(
    DERIVED / "normalised_auc.csv",
    index=False
)

auc_matrix = auc.unstack("group")

differences = (
    auc_matrix
    .drop(columns="clean")
    .sub(auc_matrix["clean"], axis=0)
)

differences["bias02_vs_iid02"] = (
    auc_matrix["bias02"] - auc_matrix["iid02"]
)

differences.to_csv(
    DERIVED / "paired_auc_by_seed.csv"
)

def summarise_pairs(values):

    values = np.asarray(values, dtype=float)

    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    margin = t.ppf(0.975, n - 1) * sd / np.sqrt(n)

    return {
        "n": n,
        "mean_delta": mean,
        "sample_sd": sd,
        "ci_lower": mean - margin,
        "ci_upper": mean + margin,
        "positive_seeds": int((values > 0).sum()),
        "negative_seeds": int((values < 0).sum())
    }


paired_rows = []
sensitivity_rows = []

for mode in ["iid", "bias"]:

    mode_data = differences.xs(mode, level="mode")

    for group in differences.columns:

        values = mode_data[group].sort_index()

        row = {
            "test_error": mode,
            "comparison": group
        }

        for seed, value in values.items():
            row[f"seed_{seed}"] = value

        row.update(summarise_pairs(values))

        paired_rows.append(row)

        for seed in values.index:

            sensitivity_rows.append({
                "test_error": mode,
                "comparison": group,
                "omitted_seed": seed,
                "remaining_mean": values.drop(seed).mean()
            })

paired_table = pd.DataFrame(paired_rows)

paired_table.to_csv(
    DERIVED / "table_1_paired_auc.csv",
    index=False
)

pd.DataFrame(sensitivity_rows).to_csv(
    DERIVED / "leave_one_seed_out.csv",
    index=False
)

interaction = (
    differences.xs("bias", level="mode")
    - differences.xs("iid", level="mode")
)

interaction_rows = []

for group in interaction.columns:

    values = interaction[group]

    row = {
        "comparison": group,
        **summarise_pairs(values)
    }

    for seed, value in values.items():
        row[f"seed_{seed}"] = value

    interaction_rows.append(row)

interaction_table = pd.DataFrame(interaction_rows)

interaction_table.to_csv(
    DERIVED / "table_2_error_contrasts.csv",
    index=False
)

print("Table 1 - Paired Normalised AUC Differences")

display(paired_table.round(2))

print("Table 2 - Persistent Bias Minus Independent Noise")

display(interaction_table.round(2))

fig, axes = plt.subplots(
    1, 2,
    figsize=(9, 4.5),
    sharey=True
)

comparison_groups = [
    "iid01", "iid02", "iid04", "bias02"
]

for ax, mode in zip(axes, ["iid", "bias"]):

    mode_data = differences.xs(mode, level="mode")

    for index, group in enumerate(comparison_groups):

        values = mode_data[group].sort_index()

        offsets = np.linspace(-0.14, 0.14, len(values))

        ax.scatter(
            index + offsets,
            values,
            color=COLORS[group],
            s=32,
            alpha=0.8
        )

        statistics = summarise_pairs(values)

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

control_table = paired_table[
    paired_table.comparison == "bias02_vs_iid02"
].copy()

control_table.to_csv(
    DERIVED / "matched_training_control.csv",
    index=False
)

print("Matched Training Control: Bias 0.02 Minus IID 0.02")

display(control_table.round(3))

table_display = paired_table.copy()

table_display["Mean +/- SD"] = table_display.apply(
    lambda row: f"{row.mean_delta:+.1f} +/- {row.sample_sd:.1f}",
    axis=1
)

table_display["95% CI"] = table_display.apply(
    lambda row: f"[{row.ci_lower:.1f}, {row.ci_upper:.1f}]",
    axis=1
)

table_display["Positive"] = table_display.positive_seeds.map(
    lambda value: f"{value}/5"
)

comparison_labels = {
    "iid01": "IID 0.01 vs clean",
    "iid02": "IID 0.02 vs clean",
    "iid04": "IID 0.04 vs clean",
    "bias02": "Bias 0.02 vs clean",
    "bias02_vs_iid02": "Bias vs IID (0.02)"
}

table_display["Test error"] = table_display.test_error.map(
    MODE_LABELS
)

table_display["Comparison"] = table_display.comparison.map(
    comparison_labels
)

table_display = table_display[
    [
        "Test error",
        "Comparison",
        "Mean +/- SD",
        "95% CI",
        "Positive"
    ]
]

fig, ax = plt.subplots(figsize=(10, 4.3))

ax.axis("off")

table = ax.table(
    cellText=table_display.values,
    colLabels=table_display.columns,
    cellLoc="center",
    colWidths=[0.21, 0.24, 0.20, 0.22, 0.13],
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.65)

for (row, column), cell in table.get_celld().items():

    cell.set_edgecolor("#CCD5DF")
    cell.set_linewidth(0.5)

    if row == 0:
        cell.set_facecolor("#244562")
        cell.set_text_props(color="white", weight="bold")

    elif row % 2 == 0:
        cell.set_facecolor("#F0F4F8")

fig.tight_layout()

save_figure(fig, "table_1_paired_auc")

print("All statistical comparisons completed.")
print("Independent training seeds per group:", len(TRAINING_SEEDS))
print("Confidence level: 95%")
print("AUC normalisation range:", test_range)
print("Figures saved in PNG and PDF formats.")

save_block(7)

print("BLOCK 7 COMPLETE")