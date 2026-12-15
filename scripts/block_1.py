print("BLOCK 1 - Environment and Configuration")

import sys
import subprocess
import os
import json
import time
import shutil
import hashlib
import platform
import urllib.request
import zipfile
import inspect
import linecache

from pathlib import Path
from datetime import datetime
from importlib.metadata import version

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "gymnasium==1.2.2",
    "tyro",
    "tensorboard",
    "scipy",
    "numpy",
    "pandas",
    "matplotlib",
    "torch"
])

import gymnasium as gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from scipy.stats import t
from scipy.integrate import trapezoid
from IPython.display import display, Image

torch.set_num_threads(1)

ROOT = Path("/content/PPO_CartPole") if Path("/content").exists() else Path.cwd() / "PPO_CartPole"

SRC = ROOT / "src"
CONFIGS = ROOT / "configs"
SCRIPTS = ROOT / "scripts"
RAW = ROOT / "results" / "raw"
DERIVED = ROOT / "results" / "derived"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
ENVIRONMENT = ROOT / "environment"
LICENSES = ROOT / "licenses"

for folder in [
    SRC, CONFIGS, SCRIPTS, RAW, DERIVED,
    FIGURES, MODELS, ENVIRONMENT, LICENSES
]:
    folder.mkdir(parents=True, exist_ok=True)

COMMIT = "fe8d8a03c41a7ef5b523e2e354bd01c363e786bb"
SOURCE = f"https://raw.githubusercontent.com/vwxyzjn/cleanrl/{COMMIT}"
PPO = SRC / "ppo.py"

urllib.request.urlretrieve(
    f"{SOURCE}/cleanrl/ppo.py",
    PPO
)

urllib.request.urlretrieve(
    f"{SOURCE}/LICENSE",
    LICENSES / "CleanRL_LICENSE.txt"
)

SOURCE_HASH = hashlib.sha256(PPO.read_bytes()).hexdigest()

EXPECTED_HASH = (
    "d8dfbb7ac0b21e747b77d6e6673e566d"
    "b4d6cdacc83bcebcd19cf87ad0e459ae"
)

assert SOURCE_HASH == EXPECTED_HASH, "CleanRL source verification failed."

ENV_ID = "CartPole-v1"

BASELINE_SEEDS = [1, 2, 3]
TRAINING_SEEDS = [1, 2, 3, 4, 5]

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

INITIAL_SD = [0.00, 0.01, 0.02, 0.04, 0.08]
EXTENDED_SD = [0.00, 0.08, 0.12, 0.20, 0.30, 0.45]

INITIAL_EPISODES = 30
EXTENDED_EPISODES = 60
TOTAL_TIMESTEPS = 500224
NUM_ENVS = 4
NUM_STEPS = 128

CONFIG = {
    "environment": ENV_ID,
    "algorithm": "PPO",
    "implementation": "CleanRL",
    "source_repository": "https://github.com/vwxyzjn/cleanrl",
    "source_commit": COMMIT,
    "source_sha256": SOURCE_HASH,
    "baseline_seeds": BASELINE_SEEDS,
    "training_seeds": TRAINING_SEEDS,
    "training_groups": GROUPS,
    "initial_test_sd_rad": INITIAL_SD,
    "extended_test_sd_rad": EXTENDED_SD,
    "initial_episodes": INITIAL_EPISODES,
    "extended_episodes": EXTENDED_EPISODES,
    "initial_evaluation_seed_start": 10000,
    "extended_evaluation_seed_start": 20000,
    "training_noise_seed_suffix": 2026,
    "evaluation_noise_seed_suffix": 2027,
    "total_timesteps": TOTAL_TIMESTEPS,
    "num_envs": NUM_ENVS,
    "num_steps": NUM_STEPS,
    "learning_rate": 0.00025,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_coef": 0.2,
    "update_epochs": 4,
    "num_minibatches": 4,
    "entropy_coefficient": 0.01,
    "value_coefficient": 0.5,
    "device": "CPU",
    "evaluation_action": "Greedy",
    "training_noise_clipping": False
}

(CONFIGS / "experiment_config.json").write_text(
    json.dumps(CONFIG, indent=4)
)

PACKAGES = [
    "torch", "gymnasium", "numpy", "pandas",
    "matplotlib", "scipy", "tyro", "tensorboard",
    "ipython"
]

VERSIONS = {package: version(package) for package in PACKAGES}

(ENVIRONMENT / "software_versions.json").write_text(
    json.dumps({
        "python": platform.python_version(),
        **VERSIONS
    }, indent=4)
)

(ROOT / "requirements.txt").write_text(
    "\n".join(
        f"{package}=={value.split('+')[0]}"
        for package, value in VERSIONS.items()
    ) + "\n"
)

hardware = {
    "platform": platform.platform(),
    "processor": platform.processor(),
    "logical_cpu_count": os.cpu_count(),
    "torch_threads": torch.get_num_threads(),
    "device": "CPU"
}

if shutil.which("lscpu"):
    hardware["cpu_information"] = subprocess.check_output(
        ["lscpu"], text=True
    )

if Path("/proc/meminfo").exists():
    hardware["memory"] = Path("/proc/meminfo").read_text().splitlines()[0]

(ENVIRONMENT / "hardware.json").write_text(
    json.dumps(hardware, indent=4)
)

def save_block(number):
    frame = inspect.currentframe().f_back
    source = "".join(linecache.getlines(frame.f_code.co_filename))

    if "get_ipython" in globals():
        history = get_ipython().history_manager.input_hist_raw
        marker = f'print("BLOCK {number} -'
        matches = [
            cell for cell in history
            if cell.strip().startswith(marker)
        ]
        if matches:
            source = matches[-1]

    if source.strip():
        compile(source, f"block_{number}.py", "exec")
        (SCRIPTS / f"block_{number}.py").write_text(source)

def save_figure(fig, name):
    fig.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    fig.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )
    plt.show()
    plt.close(fig)

env = gym.make(ENV_ID)

print("CleanRL source verified.")
print("Environment:", ENV_ID)
print("Observation dimensions:", env.observation_space.shape)
print("Number of actions:", env.action_space.n)
print("Maximum episode length:", env.spec.max_episode_steps)
print("Training seeds:", TRAINING_SEEDS)
print("Training conditions:", len(GROUPS))
print("Main training policies:", len(GROUPS) * len(TRAINING_SEEDS))
print("Training steps per policy:", TOTAL_TIMESTEPS)
print("PyTorch version:", torch.__version__)
print("Gymnasium version:", gym.__version__)
print("Device: CPU")

env.close()

save_block(1)

print("BLOCK 1 COMPLETE")