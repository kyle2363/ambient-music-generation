import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("checkpoints/training_log.csv")

train = df[df["lr"].notna()].copy()
val = df[df["lr"].isna()].copy()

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
plt.savefig("checkpoints/training_plot.png", dpi=150)
plt.close()
print("Saved checkpoints/training_plot.png")
