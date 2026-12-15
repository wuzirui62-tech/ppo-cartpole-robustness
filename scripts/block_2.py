print("BLOCK 2 - Pilot Experiment")

import runpy
import types
import random
import contextlib

sys.modules["tensorboard.compat.notf"] = types.ModuleType(
    "tensorboard.compat.notf"
)

class AngleObservation(gym.ObservationWrapper):

    def __init__(self, env, mode, sd):
        super().__init__(env)
        self.mode = mode
        self.sd = sd
        self.rng = None
        self.offset = 0.0

    def reset(self, *, seed=None, options=None):
        if seed is not None or self.rng is None:
            noise_seed = (
                np.random.SeedSequence([seed, 2026])
                if seed is not None else None
            )
            self.rng = np.random.default_rng(noise_seed)

        self.offset = (
            self.rng.normal(0.0, self.sd)
            if self.mode == "bias" else 0.0
        )

        return super().reset(seed=seed, options=options)

    def observation(self, obs):
        x = obs.copy()

        if self.mode == "iid":
            x[2] += self.rng.normal(0.0, self.sd)

        elif self.mode == "bias":
            x[2] += self.offset

        return x


def train(group, seed, mode, sd, budget=TOTAL_TIMESTEPS):

    folder = RAW / group / f"seed_{seed}"
    model_dir = MODELS / group
    model = model_dir / f"seed_{seed}.pt"

    folder.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    csv_path = folder / "training_returns.csv"
    metadata_path = folder / "run_metadata.json"

    parameters = {
        "group": group,
        "seed": seed,
        "mode": mode,
        "sd_rad": sd,
        "budget": budget,
        "source_commit": COMMIT
    }

    if model.exists() and csv_path.exists() and metadata_path.exists():
        previous = json.loads(metadata_path.read_text())

        if (
            previous.get("parameters") == parameters
            and previous.get("actual_steps") == budget
            and previous.get("complete") is True
        ):
            print(f"{group} | Seed {seed} | Completed run found")
            return pd.read_csv(csv_path)

    original_make = gym.make
    original_step = gym.vector.SyncVectorEnv.step
    original_argv = sys.argv.copy()
    original_directory = Path.cwd()

    records = []
    counter = {"steps": 0}

    returns = np.zeros(NUM_ENVS, dtype=float)
    lengths = np.zeros(NUM_ENVS, dtype=int)
    previous_done = np.zeros(NUM_ENVS, dtype=bool)

    def make_environment(env_id, *args, **kwargs):
        environment = original_make(env_id, *args, **kwargs)

        if env_id == ENV_ID and mode != "clean":
            environment = AngleObservation(environment, mode, sd)

        return environment

    def logged_step(vector_env, actions):

        result = original_step(vector_env, actions)

        observations, rewards, terminated, truncated, info = result

        counter["steps"] += vector_env.num_envs

        active = ~previous_done

        returns[active] += np.asarray(rewards)[active]
        lengths[active] += 1

        finished = np.logical_or(terminated, truncated)

        for index in np.flatnonzero(finished):
            records.append({
                "global_step": counter["steps"],
                "environment_index": int(index),
                "episode_return": float(returns[index]),
                "episode_length": int(lengths[index])
            })

            returns[index] = 0.0
            lengths[index] = 0

        previous_done[:] = finished

        return observations, rewards, terminated, truncated, info

    arguments = [
        str(PPO),
        "--env-id", ENV_ID,
        "--seed", str(seed),
        "--total-timesteps", str(budget),
        "--num-envs", str(NUM_ENVS),
        "--num-steps", str(NUM_STEPS),
        "--no-cuda"
    ]

    print(
        f"Training {group} | Seed {seed} | "
        f"SD {sd:.2f} rad | Steps {budget:,}",
        flush=True
    )

    start = time.perf_counter()

    try:
        gym.make = make_environment
        gym.vector.SyncVectorEnv.step = logged_step

        sys.argv = arguments
        os.chdir(folder)

        with open(folder / "training.log", "w") as log:
            with contextlib.redirect_stdout(log):
                result = runpy.run_path(
                    str(PPO),
                    run_name="__main__"
                )

    finally:
        gym.make = original_make
        gym.vector.SyncVectorEnv.step = original_step
        sys.argv = original_argv
        os.chdir(original_directory)

    elapsed = time.perf_counter() - start

    actual_steps = int(result["global_step"])

    assert actual_steps == budget, "Training budget mismatch."
    assert len(records) > 0, "No completed episodes recorded."

    data = pd.DataFrame(records)

    assert data.episode_return.between(1, 500).all()
    assert np.allclose(data.episode_return, data.episode_length)

    data.to_csv(csv_path, index=False)

    temporary_model = model.with_suffix(".tmp")
    torch.save(result["agent"].state_dict(), temporary_model)
    temporary_model.replace(model)

    metadata = {
        "parameters": parameters,
        "actual_steps": actual_steps,
        "completed_episodes": len(data),
        "training_seconds": elapsed,
        "final_20_episode_mean": float(
            data.episode_return.tail(20).mean()
        ),
        "effective_arguments": vars(result["args"]),
        "complete": True
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4, default=str)
    )

    print(
        f"Completed | Episodes: {len(data)} | "
        f"Final mean: {metadata['final_20_episode_mean']:.2f} | "
        f"Time: {elapsed:.1f} s",
        flush=True
    )

    return data


pilot = train("pilot", 1, "clean", 0.0, 10240)

assert (MODELS / "pilot" / "seed_1.pt").exists()

print("Completed episodes:", len(pilot))
print("Mean return:", round(pilot.episode_return.mean(), 2))
print("Maximum return:", pilot.episode_return.max())
print("Training and logging checks passed.")

save_block(2)

print("BLOCK 2 COMPLETE")