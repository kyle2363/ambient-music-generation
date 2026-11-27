"""Time conditioning (V4 step 1): bucketed seconds since the track start and
until the track end, one pair per delayed input row.

Input row s of the delayed pattern is the step that predicts codebook 0 of frame
s, so it carries the position of frame `start + s` (clamped to the track).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

EDGES_SECONDS = (5.0, 15.0, 30.0, 60.0)  # buckets 0-5, 5-15, 15-30, 30-60, 60+
N_ELAPSED = len(EDGES_SECONDS)+1
UNKNOWN_REMAINING = N_ELAPSED          # extra "remaining" bucket for capped recordings
N_REMAINING = N_ELAPSED+1
LONG_BUCKET = N_ELAPSED-1              # 60+ s


def bucket(seconds: torch.Tensor) -> torch.Tensor:
    edges = torch.tensor(EDGES_SECONDS, dtype=seconds.dtype, device=seconds.device)
    return torch.bucketize(seconds, edges, right=True)


def row_buckets(start, track_frames, steps, frame_rate, *, end_known=True, device=None):
    """(elapsed, remaining) bucket ids, int64 [steps], for one crop. `track_frames`
    None or end_known False gives the unknown remaining bucket."""
    frame = start+torch.arange(steps, device=device, dtype=torch.float64)
    if track_frames is not None:
        frame = frame.clamp(max=max(track_frames-1, 0))
    elapsed = bucket(frame/frame_rate)
    if track_frames is None or not end_known:
        remaining = torch.full_like(elapsed, UNKNOWN_REMAINING)
    else:
        remaining = bucket((track_frames-frame)/frame_rate)
    return elapsed, remaining


def batch_buckets(store, descriptors, steps, device=None):
    """Bucket ids [B, steps] from training/evaluation crop descriptors."""
    capped = capped_groups(store)
    pairs = []
    for d in descriptors:
        group = store.groups[d['group']]
        member = group['variants'][d['variant']-1] if d.get('variant') else group
        pairs.append(row_buckets(d['start'], member['frames'], steps, store.frame_rate,
                                 end_known=d['group'] not in capped, device=device))
    return torch.stack([e for e, _ in pairs]), torch.stack([r for _, r in pairs])


def capped_groups(store):
    """Groups whose stored recording was cut at the encoder's duration cap, read from
    the hash-verified cache index (the representative at the group's offset)."""
    if not hasattr(store, '_capped_groups'):
        index = json.loads(Path(store.manifest['cache_index']).read_text(encoding='utf-8'))
        by_offset = {s['offset']: s for s in index['songs']}
        capped = set()
        for gid, group in store.groups.items():
            song = by_offset.get(group['offset'])
            if song is None:
                raise ValueError('Cache index has no recording at a group offset')
            if (song.get('source') or {}).get('capped', False):
                capped.add(gid)
        store._capped_groups = capped
    return store._capped_groups


def generation_buckets(batch, steps, frame_rate, *, elapsed_start_seconds=60.0, end_seconds=None, device=None):
    """Sampling default: elapsed starts mid-song, remaining held at 60+. With
    `end_seconds` (the generated clip's length counted from elapsed_start) the
    remaining bucket ramps down to zero at that point, asking for an ending."""
    start = round(elapsed_start_seconds*frame_rate)
    if end_seconds is None:
        elapsed, _ = row_buckets(start, None, steps, frame_rate, device=device)
        remaining = torch.full_like(elapsed, LONG_BUCKET)
    else:
        elapsed, remaining = row_buckets(start, start+round(end_seconds*frame_rate), steps, frame_rate, device=device)
    return elapsed.expand(batch, -1), remaining.expand(batch, -1)
