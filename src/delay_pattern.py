"""
delay_pattern.py — Phase 2: Delay pattern for multi-codebook flattening.

============================================================================
  HOW TO USE THIS FILE
============================================================================
This is a SKELETON. Every function body is a `raise NotImplementedError`
followed by a detailed IMPLEMENTATION GUIDE in a triple-quoted block.
Read the guide, delete the `raise` line, and write your own code where the
guide says "YOUR CODE HERE".

Goal: convert between EnCodec's [n_q, T] codebook layout and the flat
single-stream layout the Transformer LM trains on.

The delay pattern (from MusicGen) shifts codebook k by k steps so the model
emits one code per step. This turns [n_q, T] into a flat sequence of
length T + n_q - 1.

    apply_delay_pattern    : [n_q, T]        -> [n_q, T + n_q - 1]  (shifted)
    revert_delay_pattern   : [n_q, T + n_q-1]-> [n_q, T]            (un-shifted)
    flatten_delayed        : [n_q, T']       -> [T']                 (interleave)
    unflatten_delayed      : [T']            -> [n_q, T']            (de-interleave)

Run the test:
    .\.venv\\Scripts\\python.exe -m pytest tests/test_delay_pattern.py -s
============================================================================
"""

from __future__ import annotations

import torch


# ============================================================================
#  apply_delay_pattern
# ============================================================================
def apply_delay_pattern(codes: torch.Tensor, pad_value: int = 0) -> torch.Tensor:
    """Shift codebook k by k steps to create the delay pattern.

    Parameters
    ----------
    codes : torch.Tensor  shape [n_q, T]  dtype long
        Raw EnCodec codes (one codebook per row).
    pad_value : int
        Value to fill the shifted-in positions (typically 0 or a special
        pad token). Default 0.

    Returns
    -------
    delayed : torch.Tensor  shape [n_q, T + n_q - 1]  dtype long
        Codebook k is shifted right by k positions. Column j now contains
        the codes that the LM should predict at step j.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. n_q, T = codes.shape
    2. Create output tensor of shape [n_q, T + n_q - 1] filled with pad_value:
         out = torch.full((n_q, T + n_q - 1), pad_value, dtype=codes.dtype)
    3. For each codebook k in range(n_q):
         out[k, k:k+T] = codes[k]
       i.e. place codebook k starting at column k.
    4. Return out.

    Visual (n_q=3, T=4):
      codes:        c00 c01 c02 c03
                    c10 c11 c12 c13
                    c20 c21 c22 c23
      delayed:      c00 c01 c02 c03 pad  pad
                    pad c10 c11 c12 c13 pad
                    pad pad c20 c21 c22 c23
    """
    n_q, T = codes.shape
    out = torch.full((n_q, T + n_q - 1), pad_value, dtype=codes.dtype)

    for k in range(n_q):
        out[k, k:k+T] = codes[k]
    return out


# ============================================================================
#  revert_delay_pattern
# ============================================================================
def revert_delay_pattern(delayed: torch.Tensor, T: int) -> torch.Tensor:
    """Remove the delay pattern shifts to recover the original codebook layout.

    Parameters
    ----------
    delayed : torch.Tensor  shape [n_q, T + n_q - 1]  dtype long
        The delayed codes (output of apply_delay_pattern or LM generation).
    T : int
        The original number of frames (before delay). The caller must know
        this since the delay added n_q-1 extra columns.

    Returns
    -------
    codes : torch.Tensor  shape [n_q, T]  dtype long
        The un-shifted codes, ready for EnCodec decoding.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. n_q = delayed.shape[0]
    2. Create output tensor of shape [n_q, T]:
         out = torch.empty((n_q, T), dtype=delayed.dtype)
    3. For each codebook k in range(n_q):
         out[k] = delayed[k, k:k+T]
       i.e. slice out the k-shifted codebook.
    4. Return out.

    This is the inverse of apply_delay_pattern. During generation the delayed
    tensor may have pad values in the lower triangle (before the first real
    code of codebook k); those positions should not appear in the sliced
    output since we start at column k.
    """
    n_q = delayed.shape[0]
    out = torch.empty((n_q, T), dtype=delayed.dtype)
    for k in range(n_q):
        out[k] = delayed[k, k:k+T]

    return out

# ============================================================================
#  flatten_delayed
# ============================================================================
def flatten_delayed(delayed: torch.Tensor) -> torch.Tensor:
    """Interleave the delayed codebooks into a single flat token stream.

    Parameters
    ----------
    delayed : torch.Tensor  shape [n_q, T']  dtype long
        The delayed codes (output of apply_delay_pattern).

    Returns
    -------
    flat : torch.Tensor  shape [T']  dtype long
        A single 1-D sequence. Token at index j comes from the codebook
        that is "active" at step j. With the delay pattern there is exactly
        one non-pad code per column, so we take the column-wise values.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    There are two common flattening strategies:

    STRATEGY A — column-major interleave (simple, MusicGen-style):
      The delayed matrix has one "real" code per column at the position
      where the codebook's shift aligns. But in practice MusicGen flattens
      by reading the delayed matrix column-by-column, taking ALL n_q values
      per column, producing a sequence of length n_q * T'.

      flat = delayed.t().reshape(-1)   # [T', n_q] -> [T' * n_q]

      This gives the LM n_q tokens per time-step. The LM predicts codebook 0
      first, then 1, etc. This is the approach MusicGen actually uses.

    STRATEGY B — diagonal extraction (one token per step):
      Only works if you want a single code per step. NOT what MusicGen does.
      Skip this unless you have a specific reason.

    Use STRATEGY A. The LM vocabulary is then 1024 (shared across codebooks)
    and the model learns which codebook index it is predicting from the
    position modulo n_q.

    1. flat = delayed.transpose(0, 1).reshape(-1)   # [T' * n_q]
    2. Return flat (dtype long, 1-D).
    """
    flat = delayed.transpose(0, 1).reshape(-1) 
    return flat


# ============================================================================
#  unflatten_delayed
# ============================================================================
def unflatten_delayed(flat: torch.Tensor, n_q: int) -> torch.Tensor:
    """Reverse flatten_delayed: reshape a flat stream back to [n_q, T'].

    Parameters
    ----------
    flat : torch.Tensor  shape [T' * n_q]  dtype long
        The flat token stream (output of flatten_delayed or LM generation).
    n_q : int
        Number of codebooks.

    Returns
    -------
    delayed : torch.Tensor  shape [n_q, T']  dtype long
        The delayed codebook matrix, ready for revert_delay_pattern.

    ------------------------------------------------------------------
    IMPLEMENTATION GUIDE
    ------------------------------------------------------------------
    1. T_prime = flat.shape[0] // n_q
    2. delayed = flat.reshape(T_prime, n_q).transpose(0, 1)  # [n_q, T']
    3. Return delayed.

    This is the exact inverse of flatten_delayed (Strategy A).
    """
    T_prime = flat.shape[0] // n_q
    delayed = flat.reshape(T_prime, n_q).transpose(0, 1)
    return delayed
