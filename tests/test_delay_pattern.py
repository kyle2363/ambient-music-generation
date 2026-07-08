"""test_delay_pattern.py — Phase 2 tests for delay-pattern helpers.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_delay_pattern.py -s
"""

from __future__ import annotations

import pytest
import torch

from src.delay_pattern import (
    apply_delay_pattern,
    revert_delay_pattern,
    build_delay_input,
    flat_to_codes,
    build_delay_loss_mask,
)
from src.encode import CODEBOOK_SIZE


# ============================================================================
#  Core delay / revert
# ============================================================================
def test_apply_delay_pattern_shape_and_shift():
    n_q, T = 3, 5
    codes = torch.arange(n_q * T).reshape(n_q, T).long()
    delayed = apply_delay_pattern(codes, pad_value=-1)
    assert delayed.shape == (n_q, T + n_q - 1), f"bad shape {tuple(delayed.shape)}"
    assert torch.equal(delayed[0, :T], codes[0])
    assert delayed[1, 0] == -1
    assert torch.equal(delayed[1, 1:T + 1], codes[1])
    assert delayed[2, 0] == -1 and delayed[2, 1] == -1
    assert torch.equal(delayed[2, 2:T + 2], codes[2])


def test_revert_delay_pattern_inverse():
    n_q, T = 4, 8
    codes = torch.randint(0, 1024, (n_q, T))
    delayed = apply_delay_pattern(codes, pad_value=0)
    recovered = revert_delay_pattern(delayed, T)
    assert recovered.shape == (n_q, T)
    assert torch.equal(recovered, codes), "revert should recover original codes"


# ============================================================================
#  Batched builders
# ============================================================================
def test_build_delay_input_preserves_content():
    B, n_q, T = 2, 4, 6
    codes = torch.randint(0, 1024, (B, n_q, T))
    flat = build_delay_input(codes, pad_token=CODEBOOK_SIZE)
    expected_len = (T + n_q - 1) * n_q
    assert flat.shape == (B, expected_len), f"expected ({B}, {expected_len}), got {flat.shape}"
    # Recover and compare
    recovered = flat_to_codes(flat, n_q, T)
    assert torch.equal(recovered, codes), "flat_to_codes should invert build_delay_input"


def test_build_delay_input_pad_positions():
    B, n_q, T = 1, 3, 4
    codes = torch.full((B, n_q, T), 42, dtype=torch.long)
    flat = build_delay_input(codes, pad_token=999)
    T_delayed = T + n_q - 1  # = 6
    # flat is [B, T_delayed * n_q] = [1, 18]
    flat_2d = flat.reshape(B, T_delayed, n_q)
    # Column 0, row 0 should be codebook 0, frame 0
    assert flat_2d[0, 0, 0] == 42, "first valid position should be 42"
    # Column 1, row 0 is codebook 1, frame -1 (pad)
    assert flat_2d[0, 0, 1] == 999, "first column codebook 1 should be pad"
    assert flat_2d[0, 0, 2] == 999, "first column codebook 2 should be pad"
    # Column 1, row 0 is codebook 0, frame 1
    assert flat_2d[0, 1, 0] == 42, "second column codebook 0 should have data"
    # Column 1, row 1 is codebook 1, frame 0
    assert flat_2d[0, 1, 1] == 42, "second column codebook 1 should have data"


def test_build_delay_loss_mask_correct():
    B, n_q, T = 1, 3, 4
    codes = torch.full((B, n_q, T), 42, dtype=torch.long)
    mask = build_delay_loss_mask(codes, pad_token=999)
    n_valid = mask.sum().item()
    # Number of valid positions = n_q * T = 12
    assert n_valid == n_q * T, f"expected {n_q * T} valid, got {n_valid}"


def test_flat_to_codes_roundtrip():
    B, n_q, T = 2, 4, 8
    codes = torch.randint(0, 1024, (B, n_q, T))
    flat = build_delay_input(codes, pad_token=CODEBOOK_SIZE)
    recovered = flat_to_codes(flat, n_q, T)
    assert torch.equal(recovered, codes), "full round-trip failed"


def test_flat_to_codes_truncation():
    B, n_q, T = 1, 4, 6
    codes = torch.randint(0, 1024, (B, n_q, T))
    flat = build_delay_input(codes, pad_token=CODEBOOK_SIZE)
    # Extra trailing tokens should be ignored
    longer_flat = torch.cat([flat, torch.full((B, 10), 0, dtype=flat.dtype)], dim=1)
    recovered = flat_to_codes(longer_flat, n_q, T)
    assert torch.equal(recovered, codes), "truncation failed"


def test_flat_to_codes_returns_correct_dtype():
    B, n_q, T = 1, 4, 6
    codes = torch.randint(0, 1024, (B, n_q, T))
    flat = build_delay_input(codes, pad_token=CODEBOOK_SIZE)
    recovered = flat_to_codes(flat, n_q, T)
    assert recovered.dtype == flat.dtype, "dtype mismatch"
