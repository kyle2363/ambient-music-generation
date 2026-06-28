import matplotlib.pyplot as plt
import pandas as pd


def plot_training(csv_path="checkpoints/training_log.csv", output_path="checkpoints/training_plot.png"):
    df = pd.read_csv(csv_path)

    if "lr" not in df.columns:
        print(f"no training data yet in {csv_path}, skipping plot")
        return

    train = df[df["lr"].notna()].copy()
    val = df[df["lr"].isna()].copy()

    if len(train) == 0:
        print(f"no training data yet in {csv_path}, skipping plot")
        return

    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(train["step"], train["train_loss"], "b-", label="train_loss", lw=1)
    ax1.plot(val["step"], val["train_loss"], "o-", color="orange", label="val_loss", lw=1, markersize=4)
    ax1.set_yscale("log")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss (log scale)", color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(train["step"], train["lr"], "r-", label="lr", lw=0.8, alpha=0.7)
    ax2.set_ylabel("Learning Rate", color="r")
    ax2.tick_params(axis="y", labelcolor="r")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.title("Training Log")
    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved {output_path}")


if __name__ == "__main__":
    plot_training()
