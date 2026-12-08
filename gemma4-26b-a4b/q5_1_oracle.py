#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""engine#3836: the CPU reference for Q5_1 (ggml block_q5_1), and its proof against gguf-py.

A block is 24 bytes per 32 values: f16 d, f16 m, uint32 qh, 16 bytes qs. With t in [0,16):

    value(t)      = d * ((qs[t] & 0xF) | (((qh >> t)      & 1) << 4)) + m
    value(t + 16) = d * ((qs[t] >> 4)  | (((qh >> (t + 16)) & 1) << 4)) + m

`qh` carries the fifth bit of every code, so one 32-value block needs exactly one 4-byte word of it. The
minimum is added, not subtracted: a K-quant's second scale is a dmin that is subtracted from a biased code,
Q5_1 instead stores a real per-block minimum `m` and adds it.

    python3 q5_1_oracle.py            # the hand vectors + the gguf-py agreement
"""
import sys

import numpy as np

QK = 32
BYTES = 24


def dequant_block(block, out=None):
    """One 24-byte block -> 32 f32 values."""
    b = (np.frombuffer(block, dtype=np.uint8) if isinstance(block, (bytes, bytearray, memoryview))
         else np.asarray(block, dtype=np.uint8))
    assert b.size == BYTES, b.size
    d = np.array(b[0:2], dtype=np.uint8).view(np.float16)[0].astype(np.float32)
    m = np.array(b[2:4], dtype=np.uint8).view(np.float16)[0].astype(np.float32)
    qh = int.from_bytes(b[4:8].tobytes(), "little")
    qs = b[8:24]
    lo = (qs & 0xF).astype(np.int32)
    hi = (qs >> 4).astype(np.int32)
    lo |= np.array([(qh >> t) & 1 for t in range(16)], dtype=np.int32) << 4
    hi |= np.array([(qh >> (t + 16)) & 1 for t in range(16)], dtype=np.int32) << 4
    if out is None:
        out = np.empty(QK, dtype=np.float32)
    out[0:16] = lo.astype(np.float32) * d + m
    out[16:32] = hi.astype(np.float32) * d + m
    return out


def dequant(raw):
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    assert raw.size % BYTES == 0, raw.size
    return np.concatenate([dequant_block(raw[i:i + BYTES]) for i in range(0, raw.size, BYTES)])


def dot_block(block, x):
    """sum(dequant_block(block) * x[0:32]) in f32, the way the kernel accumulates."""
    return float(np.dot(dequant_block(block), np.asarray(x, dtype=np.float32)[0:QK]))


def main():
    # hand vectors: a block whose codes are known by construction, so a nibble/bit swap shows up as a number
    blk = bytearray(BYTES)
    blk[0:2] = np.float16(0.5).tobytes()
    blk[2:4] = np.float16(-1.0).tobytes()
    blk[4:8] = (0xA5A5A5A5).to_bytes(4, "little")
    blk[8:24] = bytes(range(16))
    v = dequant_block(bytes(blk))
    ok = True
    # qs[t] = t -> low code t, high code 0; qh = 0xA5A5A5A5 -> fifth bit is bit t (low) and bit t+16 (high)
    qh_hand = 0xA5A5A5A5
    want_lo = np.array([(t & 0xF) | (16 if (qh_hand >> t) & 1 else 0) for t in range(16)], dtype=np.float32)
    want_lo = want_lo * 0.5 - 1.0
    want_hi = np.array([0 | (16 if (qh_hand >> (t + 16)) & 1 else 0) for t in range(16)], dtype=np.float32)
    want_hi = want_hi * 0.5 - 1.0
    for name, got, want in (("lo half", v[0:16], want_lo), ("hi half", v[16:32], want_hi)):
        same = np.array_equal(got, want)
        ok &= same
        print(f"{'ok  ' if same else 'FAIL'} hand vector {name}: {got[:4]} vs {want[:4]}")
    print(f"{'ok  ' if ok else 'FAIL'} q5_1_oracle hand vectors")
    if not ok:
        return 1

    # agreement with gguf-py on random data: quantize, dequantize, compare against this file's decode
    try:
        from gguf.quants import dequantize, quantize
        from gguf.constants import GGMLQuantizationType as T
    except ImportError as exc:                      # pragma: no cover - only when gguf-py is absent
        print(f"skip gguf-py agreement: {exc}")
        return 0
    rng = np.random.default_rng(3836)
    rows, n = 8, 512
    a = (rng.standard_normal((rows, n)) * 2.0).astype(np.float32)
    raw = np.frombuffer(b"".join(quantize(a[r].copy(), T.Q5_1) for r in range(rows)), dtype=np.uint8)
    assert raw.size == rows * n // QK * BYTES, raw.size
    bad = 0
    for r in range(rows):
        mine = dequant(raw[r * n // QK * BYTES:(r + 1) * n // QK * BYTES])
        theirs = dequantize(raw[r * n // QK * BYTES:(r + 1) * n // QK * BYTES], T.Q5_1).astype(np.float64)
        if not np.allclose(mine, theirs, rtol=0, atol=1e-6):
            bad += 1
            print(f"FAIL row {r} differs from gguf-py, max |d| {np.abs(mine - theirs).max():.3e}")
    print(f"{'ok  ' if not bad else 'FAIL'} q5_1_oracle vs gguf-py: {rows - bad}/{rows} rows agree")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
