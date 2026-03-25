import os
import pandas as pd
import matplotlib.pyplot as plt

SOURCE_MONITOR = "results/source/monitor.csv"
SCRATCH_MONITOR = "results/transfer_scratch/monitor.csv"
FINETUNE_MONITOR = "results/transfer_finetune/monitor.csv"
EVAL_CSV = "results/eval_summary.csv"

FIG_DIR = "results/figures"


def load_monitor_csv(path: str):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, skiprows=1)
    df["timesteps"] = df["l"].cumsum()
    df["reward_smooth"] = df["r"].rolling(window=20, min_periods=1).mean()
    return df


def plot_learning_curve(df: pd.DataFrame, title: str, out_path: str, label: str):
    plt.figure(figsize=(8, 5))
    plt.plot(df["timesteps"], df["reward_smooth"], label=label)
    plt.xlabel("Timesteps")
    plt.ylabel("Episode reward (smoothed)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_transfer_comparison(df_scratch: pd.DataFrame, df_finetune: pd.DataFrame, out_path: str):
    plt.figure(figsize=(8, 5))
    plt.plot(df_scratch["timesteps"], df_scratch["reward_smooth"], label="From scratch")
    plt.plot(df_finetune["timesteps"], df_finetune["reward_smooth"], label="Fine-tuning")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode reward (smoothed)")
    plt.title("Transfer task: scratch vs fine-tuning")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_eval_barplot(df_eval: pd.DataFrame, out_path: str):
    df_plot = df_eval.copy().sort_values("label")
    plt.figure(figsize=(9, 5))
    plt.bar(df_plot["label"], df_plot["mean_return"])
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Mean return")
    plt.title("Evaluation summary")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    df_source = load_monitor_csv(SOURCE_MONITOR)
    if df_source is not None:
        plot_learning_curve(
            df=df_source,
            title="Source training",
            out_path=os.path.join(FIG_DIR, "source_learning_curve.png"),
            label="Source policy",
        )

    df_scratch = load_monitor_csv(SCRATCH_MONITOR)
    df_finetune = load_monitor_csv(FINETUNE_MONITOR)
    if df_scratch is not None and df_finetune is not None:
        plot_transfer_comparison(
            df_scratch=df_scratch,
            df_finetune=df_finetune,
            out_path=os.path.join(FIG_DIR, "transfer_comparison.png"),
        )

    if os.path.exists(EVAL_CSV):
        df_eval = pd.read_csv(EVAL_CSV)
        plot_eval_barplot(
            df_eval=df_eval,
            out_path=os.path.join(FIG_DIR, "eval_barplot.png"),
        )

    print(f"Figures saved in: {FIG_DIR}")


if __name__ == "__main__":
    main()
