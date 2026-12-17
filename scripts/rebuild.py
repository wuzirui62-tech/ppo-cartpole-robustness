import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import t


def training(raw, config):
    curves, baselines, runs = [], [], []
    groups = {"baseline_reproduction": ["clean", 0.0], **config["training_groups"]}
    for group, (mode, sd) in groups.items():
        baseline = group == "baseline_reproduction"
        for seed in config["baseline_seeds" if baseline else "training_seeds"]:
            folder = raw / group / f"seed_{seed}"
            meta = json.loads((folder / "run_metadata.json").read_text())
            data = pd.read_csv(folder / "training_returns.csv")
            reward = data.episode_return
            params = meta["parameters"]
            if not (
                meta["complete"] and meta["actual_steps"] == config["total_timesteps"]
                and (params["group"], params["seed"], params["mode"], params["sd_rad"])
                == (group, seed, mode, sd)
                and len(data) == meta["completed_episodes"] and len(data) >= 100
                and data.global_step.is_monotonic_increasing
                and reward.eq(data.episode_length).all() and reward.between(1, 500).all()
            ):
                raise ValueError(f"Inconsistent training records in {folder}")
            stats = dict(seed=seed, training_steps=meta["actual_steps"],
                         completed_episodes=len(data), final_20_mean=reward.tail(20).mean(),
                         final_100_mean=reward.tail(100).mean())
            if baseline:
                curves.append(data.assign(seed=seed, moving_average=reward.rolling(20).mean()))
                baselines.append(dict(**stats, maximum_return=reward.max()))
            else:
                runs.append(dict(group=group, training_mode=mode, training_sd_rad=sd,
                                 **stats, training_seconds=meta["training_seconds"]))

    runs = pd.DataFrame(runs)
    overview = runs.groupby("group").agg(
        policies=("seed", "count"), mean_return=("final_100_mean", "mean"),
        sample_sd=("final_100_mean", "std"), training_seconds=("training_seconds", "sum")
    ).reindex(config["training_groups"].keys())
    return {
        "baseline_learning_curves": pd.concat(curves, ignore_index=True),
        "baseline_summary": pd.DataFrame(baselines),
        "training_summary": runs,
        "training_overview": overview.reset_index(),
    }


def episodes(raw, config, stage):
    groups = config["training_groups"]
    seeds = config["training_seeds"]
    modes = ["iid", "bias"]
    if stage == "initial":
        groups = [name for name, (mode, sd) in groups.items() if mode != "bias"]
        seeds, modes = config["baseline_seeds"], ["iid"]
    levels = config[f"{stage}_test_sd_rad"]
    start = config[f"{stage}_evaluation_seed_start"]
    trials = range(start, start + config[f"{stage}_episodes"])
    keys = ["group", "seed", "mode", "sd", "episode_seed"]
    frames = []
    for group, seed in product(groups, seeds):
        path = raw / f"{stage}_evaluation" / group / f"seed_{seed}.csv"
        data = pd.read_csv(path)
        expected = set(product([group], [seed], modes, levels, trials))
        if len(data) != len(expected) or set(data[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Missing, duplicated or unexpected evaluation conditions in {path}")
        if not (
            not data.isna().any().any() and data.score.between(1, 500).all()
            and data.score.eq(data.episode_length).all() and data.switch_rate.between(0, 1).all()
            and data.failure.isin([0, 1]).all()
            and data.failure.eq(data.termination_cause.ne("timeout")).all()
        ):
            raise ValueError(f"Invalid episode measurements in {path}")
        frames.append(data)
    return pd.concat(frames, ignore_index=True)


def means_and_sds(frame, keys, metrics):
    result = frame.groupby(keys)[metrics].agg(["mean", "std"])
    result.columns = ["_".join(label) for label in result.columns]
    return result.reset_index()


def evaluation(initial, extended, config):
    zero = extended[extended.sd == 0].pivot(
        index=["group", "seed", "episode_seed"], columns="mode", values="score"
    )
    if not zero["iid"].equals(zero["bias"]):
        raise ValueError("The two evaluation modes disagree at zero test error.")
    initial_seeds = initial.groupby(["group", "seed", "sd"], as_index=False).score.mean()
    initial_summary = initial_seeds.groupby(["group", "sd"], as_index=False).agg(
        mean_return=("score", "mean"), sample_sd=("score", "std")
    )
    keys = ["group", "seed", "mode", "sd"]
    metrics = extended.groupby(keys, as_index=False).agg(
        mean_return=("score", "mean"), mean_abs_angle=("mean_abs_angle_rad", "mean"),
        max_abs_angle=("max_abs_angle_rad", "mean"), switch_rate=("switch_rate", "mean"),
        failure_rate=("failure", "mean")
    )
    columns = list(metrics.columns[len(keys):])
    pooled = metrics.groupby(["seed", "mode", "sd"], as_index=False)[columns].mean()
    causes = extended.groupby(keys + ["termination_cause"]).size().reset_index(name="episodes")
    causes["proportion"] = causes.episodes / config["extended_episodes"]
    counts = extended.groupby(["mode", "sd", "termination_cause"]).size().unstack(fill_value=0)
    return {
        "initial_episodes": initial, "initial_summary": initial_summary,
        "extended_episodes": extended, "extended_seed_metrics": metrics,
        "extended_summary": means_and_sds(metrics, ["group", "mode", "sd"], columns),
        "termination_summary": causes,
        "pooled_behaviour": means_and_sds(pooled, ["mode", "sd"], columns),
        "failure_counts": counts.reset_index(),
    }


def paired_stats(values):
    n = len(values)
    mean, sd = values.mean(), values.std(ddof=1)
    half_width = t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return dict(n=n, mean_delta=mean, sample_sd=sd, ci_lower=mean - half_width,
                ci_upper=mean + half_width, positive_seeds=(values > 0).sum(),
                negative_seeds=(values < 0).sum())


def seed_columns(values):
    return {f"seed_{seed}": value for seed, value in values.items()}


def comparisons(metrics):
    curves = metrics.pivot(index=["group", "seed", "mode"], columns="sd",
                           values="mean_return").sort_index(axis=1)
    x = curves.columns.to_numpy(dtype=float)
    area = trapezoid(curves.to_numpy(), x=x, axis=1) / (x[-1] - x[0])
    auc = pd.Series(area, index=curves.index, name="normalised_auc")
    by_group = auc.unstack("group")
    gains = by_group.drop(columns="clean").sub(by_group["clean"], axis=0)
    gains["bias02_vs_iid02"] = by_group["bias02"] - by_group["iid02"]
    by_mode = {m: gains.xs(m, level="mode") for m in ["iid", "bias"]}
    table, sensitivity = [], []
    for mode, frame in by_mode.items():
        for name, values in frame.items():
            keys = dict(test_error=mode, comparison=name)
            table.append({**keys, **seed_columns(values), **paired_stats(values)})
            for seed in values.index:
                sensitivity.append(dict(**keys, omitted_seed=seed,
                                        remaining_mean=values.drop(seed).mean()))
    table = pd.DataFrame(table)
    contrasts = by_mode["bias"] - by_mode["iid"]
    return {
        "normalised_auc": auc.reset_index(), "paired_auc_by_seed": gains.reset_index(),
        "table_1_paired_auc": table, "leave_one_seed_out": pd.DataFrame(sensitivity),
        "matched_training_control": table[table.comparison == "bias02_vs_iid02"],
        "table_2_error_contrasts": pd.DataFrame([
            dict(comparison=name, **paired_stats(values), **seed_columns(values))
            for name, values in contrasts.items()
        ]),
    }


def main():
    parser = argparse.ArgumentParser(description="Rebuild paper results from recorded runs.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Directory containing configs/ and results/raw/")
    parser.add_argument("--out", type=Path, help="Output directory (default: ROOT/rebuilt)")
    parser.add_argument("--check", action="store_true", help="Compare with archived CSVs")
    args = parser.parse_args()
    root = args.root.resolve()
    out = (args.out or root / "rebuilt").resolve()
    if out == root or out.is_relative_to(root / "results"):
        parser.error("Choose an output folder separate from the input data.")

    raw = root / "results" / "raw"
    config = json.loads((root / "configs" / "experiment_config.json").read_text())
    results = training(raw, config)
    initial = episodes(raw, config, "initial")
    extended = episodes(raw, config, "extended")
    results.update(evaluation(initial, extended, config))
    results.update(comparisons(results["extended_seed_metrics"]))
    if args.check:
        checked = 0
        for name, frame in results.items():
            if name in ("pooled_behaviour", "failure_counts"):
                continue
            archived = pd.read_csv(root / "results" / "derived" / f"{name}.csv")
            pd.testing.assert_frame_equal(frame.reset_index(drop=True), archived, obj=name,
                                          check_dtype=False, check_names=False, check_exact=False,
                                          rtol=1e-10, atol=1e-10)
            checked += 1
        print(f"Verified {checked} archived CSV files.")

    derived, figures = out / "results" / "derived", out / "figures"
    for directory in (derived, figures):
        directory.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(derived / f"{name}.csv", index=False)
    for window in (20, 100):
        values = results["baseline_summary"][f"final_{window}_mean"]
        print(f"Baseline, final {window} episodes: {values.mean():.2f} +/- {values.std():.2f}")
    capped = extended[extended.score == 500]
    print(f"Initial episodes: {len(initial):,}; extended episodes: {len(extended):,}")
    print(f"At return 500: {capped.failure.sum()} physical failures in {len(capped):,} episodes.")
    from paper_figures import render
    render(derived, figures)
    print(f"Results: {derived}\nFigures and tables: {figures}")


if __name__ == "__main__":
    main()
