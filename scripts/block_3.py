print("BLOCK 3 - Baseline Reproduction")

baseline_results = []
baseline_summary = []

fig, ax = plt.subplots(figsize=(7, 4.2))

for seed in BASELINE_SEEDS:

    data = train(
        "baseline_reproduction",
        seed,
        "clean",
        0.0
    )

    data = data.copy()
    data["seed"] = seed

    data["moving_average"] = (
        data.episode_return
        .rolling(20, min_periods=20)
        .mean()
    )

    baseline_results.append(data)

    baseline_summary.append({
        "seed": seed,
        "training_steps": TOTAL_TIMESTEPS,
        "completed_episodes": len(data),
        "final_20_mean": data.episode_return.tail(20).mean(),
        "final_100_mean": data.episode_return.tail(100).mean(),
        "maximum_return": data.episode_return.max()
    })

    ax.plot(
        data.global_step,
        data.moving_average,
        linewidth=1.1,
        label=f"Seed {seed}"
    )

baseline_data = pd.concat(
    baseline_results,
    ignore_index=True
)

baseline_table = pd.DataFrame(baseline_summary)

baseline_data.to_csv(
    DERIVED / "baseline_learning_curves.csv",
    index=False
)

baseline_table.to_csv(
    DERIVED / "baseline_summary.csv",
    index=False
)

ax.set_xlabel("Environment steps")
ax.set_ylabel("Training return (20-episode moving average)")
ax.set_title("PPO Baseline Learning Curves")
ax.set_ylim(0, 520)
ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()

save_figure(fig, "figure_3_baseline")

display(baseline_table.round(2))

print(
    "Final 20-episode return:",
    f"{baseline_table.final_20_mean.mean():.2f}",
    "+/-",
    f"{baseline_table.final_20_mean.std(ddof=1):.2f}"
)

print(
    "Final 100-episode return:",
    f"{baseline_table.final_100_mean.mean():.2f}",
    "+/-",
    f"{baseline_table.final_100_mean.std(ddof=1):.2f}"
)

save_block(3)

print("BLOCK 3 COMPLETE")