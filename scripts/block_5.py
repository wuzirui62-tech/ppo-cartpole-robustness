print("BLOCK 5 - Initial Noise Evaluation")

def load_actor(group, seed):

    checkpoint = MODELS / group / f"seed_{seed}.pt"

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    layers = [
        (
            state[f"actor.{index}.weight"].numpy().T,
            state[f"actor.{index}.bias"].numpy()
        )
        for index in (0, 2, 4)
    ]

    return layers


def select_action(observation, layers):

    x = observation

    for weight, bias in layers[:2]:
        x = np.tanh(x @ weight + bias)

    logits = x @ layers[2][0] + layers[2][1]

    return int(np.argmax(logits))


def evaluate_policy(
    group,
    seed,
    modes,
    levels,
    episodes,
    first_seed,
    stage
):

    directory = RAW / stage / group
    directory.mkdir(parents=True, exist_ok=True)

    output = directory / f"seed_{seed}.csv"
    timing = directory / f"seed_{seed}_metadata.json"

    expected = len(modes) * len(levels) * episodes

    if output.exists() and timing.exists():

        existing = pd.read_csv(output)

        if (
            len(existing) == expected
            and set(existing["mode"]) == set(modes)
            and set(existing["sd"]) == set(levels)
            and set(existing["episode_seed"]) == set(
                range(first_seed, first_seed + episodes)
            )
            and not existing.duplicated(
                ["group", "seed", "mode", "sd", "episode_seed"]
            ).any()
        ):
            print(f"{stage} | {group} | Seed {seed} | Completed")
            return existing

    layers = load_actor(group, seed)
    env = gym.make(ENV_ID)

    records = []
    start = time.perf_counter()

    for mode in modes:

        for sd in levels:

            for episode_seed in range(
                first_seed,
                first_seed + episodes
            ):

                obs, _ = env.reset(seed=episode_seed)

                rng = np.random.default_rng(
                    np.random.SeedSequence([episode_seed, 2027])
                )

                offset = (
                    rng.normal(0.0, sd)
                    if mode == "bias" else 0.0
                )

                score = 0.0
                steps = 0
                angle_sum = 0.0
                maximum_angle = 0.0
                switches = 0
                previous_action = None

                while True:

                    observed = obs.copy()
                    true_angle = abs(float(obs[2]))

                    angle_sum += true_angle
                    maximum_angle = max(maximum_angle, true_angle)

                    observed[2] += (
                        offset
                        if mode == "bias"
                        else rng.normal(0.0, sd)
                    )

                    action = select_action(observed, layers)

                    if previous_action is not None:
                        switches += int(action != previous_action)

                    previous_action = action

                    obs, reward, terminated, truncated, _ = env.step(
                        action
                    )

                    score += float(reward)
                    steps += 1

                    if terminated or truncated:
                        break

                system = env.unwrapped

                causes = []

                if abs(system.state[2]) > system.theta_threshold_radians:
                    causes.append("angle")

                if abs(system.state[0]) > system.x_threshold:
                    causes.append("cart")

                cause = (
                    "+".join(causes)
                    if causes else
                    "timeout" if truncated else "other"
                )

                records.append({
                    "group": group,
                    "seed": seed,
                    "mode": mode,
                    "sd": sd,
                    "episode_seed": episode_seed,
                    "score": score,
                    "episode_length": steps,
                    "mean_abs_angle_rad": angle_sum / steps,
                    "max_abs_angle_rad": maximum_angle,
                    "switch_rate": switches / max(1, steps - 1),
                    "failure": int(terminated),
                    "termination_cause": cause
                })

    env.close()

    data = pd.DataFrame(records)

    assert len(data) == expected
    assert data.score.between(1, 500).all()
    assert data.switch_rate.between(0, 1).all()

    data.to_csv(output, index=False)

    timing.write_text(
        json.dumps({
            "group": group,
            "seed": seed,
            "episodes": len(data),
            "evaluation_seconds": time.perf_counter() - start
        }, indent=4)
    )

    print(
        f"{stage} | {group} | Seed {seed} | "
        f"Episodes: {len(data)} | "
        f"Mean return: {data.score.mean():.2f}",
        flush=True
    )

    return data


INITIAL_GROUPS = ["clean", "iid01", "iid02", "iid04"]

initial_results = []

for group in INITIAL_GROUPS:

    for seed in BASELINE_SEEDS:

        initial_results.append(
            evaluate_policy(
                group,
                seed,
                ["iid"],
                INITIAL_SD,
                INITIAL_EPISODES,
                10000,
                "initial_evaluation"
            )
        )

initial = pd.concat(initial_results, ignore_index=True)

assert len(initial) == 1800

initial.to_csv(
    DERIVED / "initial_episodes.csv",
    index=False
)

initial_seed_means = (
    initial
    .groupby(["group", "seed", "sd"], as_index=False)
    .score.mean()
)

initial_summary = (
    initial_seed_means
    .groupby(["group", "sd"], as_index=False)
    .agg(
        mean_return=("score", "mean"),
        sample_sd=("score", "std")
    )
)

initial_summary.to_csv(
    DERIVED / "initial_summary.csv",
    index=False
)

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

display(initial_summary.round(3))

print("Evaluation episodes:", len(initial))
print("Maximum-return episodes:", int(initial.score.eq(500).sum()))
print("Minimum return:", initial.score.min())
print("Maximum return:", initial.score.max())

save_block(5)

print("BLOCK 5 COMPLETE")