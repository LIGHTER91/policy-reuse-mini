import os
import pandas as pd
import gymnasium as gym

from stable_baselines3 import PPO

ENV_ID = "Humanoid-v5"
SEED = 42
N_EVAL_EPISODES = 10

SOURCE_VELOCITY = 0.8
TARGET_VELOCITY = 1.2

MODELS = {
    "source_on_source": ("results/source/source_model.zip", SOURCE_VELOCITY),
    "source_on_target": ("results/source/source_model.zip", TARGET_VELOCITY),
    "scratch_on_target": ("results/transfer_scratch/scratch_model.zip", TARGET_VELOCITY),
    "finetune_on_target": ("results/transfer_finetune/finetune_model.zip", TARGET_VELOCITY),
}

OUTPUT_CSV = "results/eval_summary.csv"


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


def make_env(target_velocity: float, seed: int = 0):
    env = gym.make(ENV_ID)
    env = TargetVelocityWrapper(env, target_velocity=target_velocity)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def evaluate_model(model_path: str, target_velocity: float, n_episodes: int = 10):
    if not os.path.exists(model_path):
        return None

    env = make_env(target_velocity=target_velocity, seed=SEED)
    model = PPO.load(model_path, env=env, device="auto")

    episode_returns = []
    episode_lengths = []
    episode_tracking_errors = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0.0
        length = 0
        tracking_errors = []

        while not done and not truncated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += float(reward)
            length += 1
            tracking_errors.append(float(info.get("tracking_error", 0.0)))

        episode_returns.append(total_reward)
        episode_lengths.append(length)
        episode_tracking_errors.append(sum(tracking_errors) / max(len(tracking_errors), 1))

    env.close()

    return {
        "model_path": model_path,
        "target_velocity": target_velocity,
        "mean_return": sum(episode_returns) / len(episode_returns),
        "std_return": pd.Series(episode_returns).std(),
        "mean_episode_length": sum(episode_lengths) / len(episode_lengths),
        "mean_tracking_error": sum(episode_tracking_errors) / len(episode_tracking_errors),
    }


def main():
    rows = []
    for label, (model_path, target_velocity) in MODELS.items():
        result = evaluate_model(
            model_path=model_path,
            target_velocity=target_velocity,
            n_episodes=N_EVAL_EPISODES,
        )
        if result is None:
            print(f"Skipped missing model: {model_path}")
            continue
        result["label"] = label
        rows.append(result)

    if not rows:
        print("No models found to evaluate.")
        return

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(df.sort_values("label"))
    print(f"\nSaved evaluation summary to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
