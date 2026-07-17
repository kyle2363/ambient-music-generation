import matplotlib.pyplot as plt
import pandas as pd

train = pd.read_csv("checkpoints_ae_full/training_log.csv")
cb = pd.read_csv("checkpoints_ae_full/per_codebook_log.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.loglog(train["step"], train["train_loss"], lw=1)
ax1.set_xlabel("step")
ax1.set_title("Training loss (log-log)")
ax1.grid(True, which="both", alpha=0.3)

for col in cb.columns[1:]:
    ax2.loglog(cb["step"], cb[col], label=col, lw=1)
ax2.set_xlabel("step")
ax2.set_title("Per-codebook loss (log-log)")
ax2.legend()
ax2.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()
