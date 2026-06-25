"""test_delay_pattern.py — Phase 2 tests for the delay pattern.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_delay_pattern.py -s

These tests validate the delay pattern encode/decode and flatten/unflatten
round-trips. They should pass once you implement the four functions in
src/delay_pattern.py.
"""

from __future__ import annotations

import pytest
import torch

from src.delay_pattern import (
    apply_delay_pattern,
    revert_delay_pattern,
    flatten_delayed,
    unflatten_delayed,
)


# ----------------------------------------------------------------------------
#  Test 1: apply_delay_pattern shifts codebook k by k positions.
# ----------------------------------------------------------------------------
def test_apply_delay_pattern_shape_and_shift():
    n_q, T = 3, 5
    codes = torch.arange(n_q * T).reshape(n_q, T).long()
    delayed = apply_delay_pattern(codes, pad_value=-1)
    assert delayed.shape == (n_q, T + n_q - 1), f"bad shape {tuple(delayed.shape)}"
    # Codebook 0 is unshifted: delayed[0, :T] == codes[0]
    assert torch.equal(delayed[0, :T], codes[0])
    # Codebook 1 is shifted right by 1: delayed[1, 0] == pad, delayed[1, 1:T+1] == codes[1]
    assert delayed[1, 0] == -1
    assert torch.equal(delayed[1, 1:T + 1], codes[1])
    # Codebook 2 is shifted right by 2
    assert delayed[2, 0] == -1 and delayed[2, 1] == -1
    assert torch.equal(delayed[2, 2:T + 2], codes[2])


# ----------------------------------------------------------------------------
#  Test 2: revert_delay_pattern is the inverse of apply_delay_pattern.
# ----------------------------------------------------------------------------
def test_revert_delay_pattern_inverse():
    n_q, T = 4, 8
    codes = torch.randint(0, 1024, (n_q, T))
    delayed = apply_delay_pattern(codes, pad_value=0)
    recovered = revert_delay_pattern(delayed, T)
    assert recovered.shape == (n_q, T)
    assert torch.equal(recovered, codes), "revert should recover original codes"


# ----------------------------------------------------------------------------
#  Test 3: flatten then unflatten is identity.
# ----------------------------------------------------------------------------
def test_flatten_unflatten_roundtrip():
    n_q, T = 4, 6
    delayed = torch.randint(0, 1024, (n_q, T))
    flat = flatten_delayed(delayed)
    recovered = unflatten_delayed(flat, n_q)
    assert torch.equal(recovered, delayed), "flatten/unflatten should be identity"


# ----------------------------------------------------------------------------
#  Test 4: flat sequence length is correct.
# ----------------------------------------------------------------------------
def test_flatten_length():
    n_q, T = 4, 10
    delayed = torch.randint(0, 1024, (n_q, T))
    flat = flatten_delayed(delayed)
    # Strategy A: interleave -> n_q * T tokens
    assert flat.shape[0] == n_q * T, f"expected {n_q * T}, got {flat.shape[0]}"
