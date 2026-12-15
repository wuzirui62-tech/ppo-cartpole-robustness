print("BLOCK 6 - Extended Evaluation and Policy Behaviour")

extended_results = []

evaluation_number = 0

for group in GROUPS:

    for seed in TRAINING_SEEDS:

        evaluation_number += 1

        print(
            f"Policy {evaluation_number}/25",
            flush=True
        )

        extended_results.append(
            evaluate_policy(
                group,
                seed,
                ["iid", "bias"],
                EXTENDED_SD,
                EXTENDED_EPISODES,
                20000,
                "extended_evaluation"
            )
        )

extended = pd.concat(
    extended_results,
    ignore_index=True
)

keys = [
    "group",
    "seed",
    "mode",
    "sd",
    "episode_seed"
]

assert len(extended) == 18000
assert not extended.duplicated(keys).any()

assert (
    extended.groupby(
        ["group", "seed", "mode", "sd"]
    ).size().eq(60).all()
)

extended.to_csv(
    DERIVED / "extended_episodes.csv",
    index=False
)

seed_metrics = (
    extended
    .groupby(
        ["group", "seed", "mode", "sd"],
        as_index=False
    )
    .agg(
        mean_return=("score", "mean"),
        mean_abs_angle=("mean_abs_angle_rad", "mean"),
        max_abs_angle=("max_abs_angle_rad", "mean"),
        switch_rate=("switch_rate", "mean"),
        failure_rate=("failure", "mean")
    )
)

seed_metrics.to_csv(
    DERIVED / "extended_seed_metrics.csv",
    index=False
)

extended_summary = (
    seed_metrics
    .groupby(["group", "mode", "sd"])
    .agg({
        "mean_return": ["mean", "std"],
        "mean_abs_angle": ["mean", "std"],
        "max_abs_angle": ["mean", "std"],
        "switch_rate": ["mean", "std"],
        "failure_rate": ["mean", "std"]
    })
)

extended_summary.columns = [
    f"{metric}_{statistic}"
    for metric, statistic in extended_summary.columns
]

extended_summary = extended_summary.reset_index()

extended_summary.to_csv(
    DERIVED / "extended_summary.csv",
    index=False
)

termination_summary = (
    extended
    .groupby(
        ["group", "seed", "mode", "sd", "termination_cause"]
    )
    .size()
    .reset_index(name="episodes")
)

termination_summary["proportion"] = (
    termination_summary.episodes / EXTENDED_EPISODES
)

termination_summary.to_csv(
    DERIVED / "termination_summary.csv",
    index=False
)

zero_noise = extended[extended.sd == 0]

zero_check = zero_noise.pivot(
    index=["group", "seed", "episode_seed"],
    columns="mode",
    values="score"
)

assert np.allclose(zero_check["iid"], zero_check["bias"])

print("Extended evaluation checks passed.")
print("Total evaluation episodes:", len(extended))
print("Independent noise episodes:", int((extended["mode"] == "iid").sum()))
print("Persistent bias episodes:", int((extended["mode"] == "bias").sum()))
print("Training policies evaluated:", 25)

display(
    extended_summary[
        [
            "group",
            "mode",
            "sd",
            "mean_return_mean",
            "mean_return_std",
            "failure_rate_mean"
        ]
    ].round(3)
)

save_block(6)

print("BLOCK 6 COMPLETE")