"""Check what's available for overfit testing."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
import numpy as np

from src.train import TrainConfig
torch.serialization.add_safe_globals([TrainConfig])
setattr(sys.modules.get("__main__", sys.modules["builtins"]), "TrainConfig", TrainConfig)

# AE checkpoint
ckpt = torch.load('checkpoints_ae_goodOne/lm_step20000.pt', map_location='cpu', weights_only=False)
sd = ckpt.get('model', ckpt)
latent_proj_w = sd['latent_proj.weight']
latent_unproj_w = sd['latent_unproj.weight']
print(f'AE: d_model={latent_proj_w.size(1)}, latent_dim={latent_unproj_w.size(1)}, downsample=2')
print(f'AE val_loss={ckpt.get("val_loss", "N/A")}')
print(f'AE step={ckpt.get("step", "N/A")}')

# Also check step 10000
ckpt2 = torch.load('checkpoints_ae_goodOne/lm_step10000.pt', map_location='cpu', weights_only=False)
sd2 = ckpt2.get('model', ckpt2)
print(f'AE step10000 val_loss={ckpt2.get("val_loss", "N/A")}')

# Cache
with open('data/encoded_cache/cache.index.json') as f:
    idx = json.load(f)
print(f'\nCache entries: {len(idx)}')
first = list(idx.items())[0]
print(f'First clip: {first}')
n_cb, start_entry, end_entry = first[1]
print(f'n_cb={n_cb}, entries [{start_entry}, {end_entry})')
T = (end_entry - start_entry) // n_cb
print(f'T_frames={T}, total_entries={(end_entry-start_entry)}')

# Load first clip
mmap = np.memmap('data/encoded_cache/cache.bin', dtype=np.int16, mode='r')
codes = mmap[start_entry:end_entry].reshape(-1, n_cb).copy()
codes = codes.astype(np.int64)
print(f'Codes shape: {codes.shape}')
print(f'Codes range: {codes.min()} - {codes.max()}')
