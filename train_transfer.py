import os
import json
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ENV_ID = "Humanoid-v5"
SEED = 42

SOURCE_MODEL_PATH = "results/source/source_model.zip"
TARGET_VELOCITY = 1.2
TOTAL_TIMESTEPS = 200_000

SCRATCH_DIR = "results/transfer_scratch"
FINETUNE_DIR = "results/transfer_finetune"

SCRATCH_MODEL_PATH = os.path.join(SCRATCH_DIR, "scratch_model.zip")
FINETUNE_MODEL_PATH = os.path.join(FINETUNE_DIR, "finetune_model.zip")


class TargetVelocityWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, target_velocity: float, weight: float = 2.0):
        super().__init__(env)
        self.target_velocity = float(target_velocity)
        self.weight = float(weight)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x_velocity = float(info.get("x_velocity", 0.0))
        tracking_error = abs(x_velocity - self.target_velocity)
        shaped_reward = float(reward) - self.weight * tracking_error
        info["target_velocity"] = self.target_velocity
        info["tracking_error"] = tracking_error
        info["shaped_reward"] = shaped_reward
        return obs, shaped_reward, terminated, truncated, info


def make_env(target_velocity: float, monitor_path: str | None = None, seed: int = 0):
    env = gym.make(ENV_ID)
    env = TargetVelocityWrapper(env, target_velocity=target_velocity)
    if monitor_path is not None:
        env = Monitor(env, filename=monitor_path)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def train_from_scratch():
    os.makedirs(SCRATCH_DIR, exist_ok=True)
    env = make_env(
        target_velocity=TARGET_VELOCITY,
        monitor_path=os.path.join(SCRATCH_DIR, "monitor.csv"),
        seed=SEED,
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=SEED,
        tensorboard_log="results/tb",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save(SCRATCH_MODEL_PATH)
    env.close()
    print(f"Scratch model saved to: {SCRATCH_MODEL_PATH}")


def train_finetune():
    if not os.path.exists(SOURCE_MODEL_PATH):
        raise FileNotFoundError(
            f"Source model not found: {SOURCE_MODEL_PATH}\nRun train_source.py first."
        )

    os.makedirs(FINETUNE_DIR, exist_ok=True)
    env = make_env(
        target_velocity=TARGET_VELOCITY,
        monitor_path=os.path.join(FINETUNE_DIR, "monitor.csv"),
        seed=SEED,
    )

    model = PPO.load(SOURCE_MODEL_PATH, env=env, device="auto")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, reset_num_timesteps=False)
    model.save(FINETUNE_MODEL_PATH)
    env.close()
    print(f"Finetuned model saved to: {FINETUNE_MODEL_PATH}")


def save_config():
    config = {
        "env_id": ENV_ID,
        "seed": SEED,
        "target_velocity": TARGET_VELOCITY,
        "total_timesteps": TOTAL_TIMESTEPS,
        "source_model": SOURCE_MODEL_PATH,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/transfer_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def main():
    save_config()
    train_from_scratch()
    train_finetune()


if __name__ == "__main__":
    main()
