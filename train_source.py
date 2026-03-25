import os
import json
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ENV_ID = "Humanoid-v5"
SEED = 42
SOURCE_TARGET_VELOCITY = 0.8
TOTAL_TIMESTEPS = 300_000

RESULTS_DIR = "results/source"
MODEL_PATH = os.path.join(RESULTS_DIR, "source_model.zip")
MONITOR_PATH = os.path.join(RESULTS_DIR, "monitor.csv")
CONFIG_PATH = os.path.join(RESULTS_DIR, "config.json")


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


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    env = make_env(
        target_velocity=SOURCE_TARGET_VELOCITY,
        monitor_path=MONITOR_PATH,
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
    model.save(MODEL_PATH)

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "env_id": ENV_ID,
                "seed": SEED,
                "target_velocity": SOURCE_TARGET_VELOCITY,
                "total_timesteps": TOTAL_TIMESTEPS,
            },
            f,
            indent=2,
        )

    env.close()
    print(f"Source model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
