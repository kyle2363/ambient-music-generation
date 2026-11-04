import matplotlib.pyplot as plt
import pandas as pd

USE_LOG_LOG = True  # set to False for linear axes

train = pd.read_csv("checkpoints_cb2_half/training_log.csv")
cb = pd.read_csv("checkpoints_cb2_half/per_codebook_log.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

scale = "log-log" if USE_LOG_LOG else "linear"
plot = ax1.loglog if USE_LOG_LOG else ax1.plot
plot(train["step"], train["train_loss"], lw=1)
ax1.set_xlabel("step")
ax1.set_title(f"Training loss ({scale})")
ax1.grid(True, which="both", alpha=0.3)

for col in cb.columns[1:]:
    plot = ax2.loglog if USE_LOG_LOG else ax2.plot
    plot(cb["step"], cb[col], label=col, lw=1)
ax2.set_xlabel("step")
ax2.set_title(f"Per-codebook loss ({scale})")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()
