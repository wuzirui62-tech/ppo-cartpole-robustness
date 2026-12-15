print("BLOCK 4 - Main Training and Additional Control")

GROUPS = {
    "clean": ("clean", 0.00),
    "iid01": ("iid", 0.01),
    "iid02": ("iid", 0.02),
    "iid04": ("iid", 0.04),
    "bias02": ("bias", 0.02)
}

TRAINING_SEEDS = [1, 2, 3, 4, 5]
training_summary = []

total_runs = len(GROUPS) * len(TRAINING_SEEDS)
run_number = 0

for group, (mode, sd) in GROUPS.items():

    for seed in TRAINING_SEEDS:

        run_number += 1

        print(
            f"Run {run_number}/{total_runs}",
            flush=True
        )

        data = train(
            group,
            seed,
            mode,
            sd,
            TOTAL_TIMESTEPS
        )

        metadata = json.loads(
            (
                RAW / group / f"seed_{seed}" /
                "run_metadata.json"
            ).read_text()
        )

        training_summary.append({
            "group": group,
            "training_mode": mode,
            "training_sd_rad": sd,
            "seed": seed,
            "training_steps": metadata["actual_steps"],
            "completed_episodes": len(data),
            "final_20_mean": data.episode_return.tail(20).mean(),
            "final_100_mean": data.episode_return.tail(100).mean(),
            "training_seconds": metadata["training_seconds"]
        })

        pd.DataFrame(training_summary).to_csv(
            DERIVED / "training_summary.csv",
            index=False
        )

training_table = pd.DataFrame(training_summary)

assert len(training_table) == 25
assert training_table.training_steps.eq(TOTAL_TIMESTEPS).all()
assert training_table.groupby("group").size().eq(5).all()

for group in GROUPS:
    for seed in TRAINING_SEEDS:
        assert (
            MODELS / group / f"seed_{seed}.pt"
        ).exists()

training_overview = (
    training_table
    .groupby("group")
    .agg(
        policies=("seed", "count"),
        mean_return=("final_100_mean", "mean"),
        sample_sd=("final_100_mean", "std"),
        training_seconds=("training_seconds", "sum")
    )
    .reindex(GROUPS.keys())
)

training_overview.to_csv(
    DERIVED / "training_overview.csv"
)

display(training_overview.round(2))

print("Total trained policies:", len(training_table))
print("Total training steps:", training_table.training_steps.sum())
print(
    "Total training time (hours):",
    round(training_table.training_seconds.sum() / 3600, 3)
)

save_block(4)

print("BLOCK 4 COMPLETE")