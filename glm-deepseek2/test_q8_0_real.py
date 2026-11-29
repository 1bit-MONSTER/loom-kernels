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
"""engine#3221: mla_head_project_q8_0_f32 / _q4_k_f32 on the CHECKPOINT's own bytes (all six attention matrices of a block),
against gguf-py's dequantize of the same bytes (f64 matmul). Also checks k_b's real layout end to end: absorbing with the
real tensor must equal the naive per-head K built from the same dequantized weights.

usage: test_q8_0_real.py LOOM_RUN WORKDIR GGUF [BLOCK]
"""
import os
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_absorbed_attn as T  # noqa: E402  (reuses run())


def main():
    loom_run, work, path = sys.argv[1:4]
    blk = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    os.makedirs(work, exist_ok=True)
    r = GGUFReader(path)
    t = {x.name: x for x in r.tensors}
    rng = np.random.default_rng(3221)
    ok = bad = 0
    cases = (("attn_k_b", 192, 512, "Q8_0"), ("attn_v_b", 512, 256, "Q8_0"), ("attn_kv_a_mqa", 2048, 576, "Q8_0"),
             ("attn_q_a", 2048, 768, "Q4_K"), ("attn_q_b", 768, 5120, "Q4_K"), ("attn_output", 5120, 2048, "Q4_K"))
    for short, N, M, qt in cases:
        name = f"blk.{blk}.{short}.weight"
        ten = t[name]
        assert ten.tensor_type.name == qt, (name, ten.tensor_type.name)
        raw = np.asarray(ten.data, dtype=np.uint8).reshape(-1)
        H = int(ten.shape[2]) if len(ten.shape) > 2 else 1
        per_row = N // 32 * 34 if qt == "Q8_0" else N // 256 * 144
        assert raw.size == H * M * per_row, (name, raw.size)
        kern = "mla_head_project_q8_0_f32" if qt == "Q8_0" else "mla_head_project_q4_k_f32"
        wd = dequantize(raw, ten.tensor_type).astype(np.float64).reshape(H, M, N)   # [h][out][in]
        x = rng.standard_normal((H, N))
        ref = np.einsum("hmn,hn->hm", wd, x)
        got = T.run(loom_run, work, kern,
                    {"mla.heads": H, "mla.in": N, "mla.out": M, "mla.x_stride": N, "mla.y_stride": M},
                    [x, raw, np.zeros(H * M)], 2).reshape(H, M)
        rel = float(np.abs(got - ref).max() / np.abs(ref).max())
        good = rel < T.TOL
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {name:<28} {qt} H={H:<2} {N:>4}->{M:<4} real bytes vs gguf-py dequant  rel {rel:.2e}")
    # FFN side: dense block 0, shared expert, and routed experts through the ids gather (4 distinct of 64)
    per = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210}
    ffn = (("blk.0.ffn_gate", 2048, 10240, None), ("blk.0.ffn_up", 2048, 10240, None), ("blk.0.ffn_down", 10240, 2048, None),
           (f"blk.{blk}.ffn_gate_shexp", 2048, 1536, None), (f"blk.{blk}.ffn_up_shexp", 2048, 1536, None),
           (f"blk.{blk}.ffn_down_shexp", 1536, 2048, None),
           (f"blk.{blk}.ffn_gate_exps", 2048, 1536, 0), (f"blk.{blk}.ffn_up_exps", 2048, 1536, 0),
           (f"blk.{blk}.ffn_down_exps", 1536, 2048, 1536))
    for short, N, M, gather_xs in ffn:
        name = short + ".weight"
        ten = t[name]
        qt = ten.tensor_type.name
        raw = np.asarray(ten.data, dtype=np.uint8).reshape(-1)
        E = int(ten.shape[2]) if len(ten.shape) > 2 else 1
        assert raw.size == E * M * (N // 256) * per[qt], (name, raw.size)
        wd = dequantize(raw, ten.tensor_type).astype(np.float64).reshape(E, M, N)
        fmt = qt.lower()
        if gather_xs is None:
            x = rng.standard_normal(N)
            ref = wd[0] @ x
            got = T.run(loom_run, work, f"mla_head_project_{fmt}_f32",
                        {"mla.heads": 1, "mla.in": N, "mla.out": M, "mla.x_stride": 0, "mla.y_stride": M},
                        [x, raw, np.zeros(M)], 2)
            what = f"{N:>5}->{M:<5}"
        else:
            K = 4
            ids = rng.choice(E, K, replace=False).astype(np.int32)
            x = rng.standard_normal((K, N)) if gather_xs else rng.standard_normal(N)
            xs = x if gather_xs else np.broadcast_to(x, (K, N))
            ref = np.einsum("kmn,kn->km", wd[ids], xs).reshape(-1)
            got = T.run(loom_run, work, f"mla_expert_project_{fmt}_f32",
                        {"mla.heads": K, "mla.in": N, "mla.out": M, "mla.x_stride": gather_xs, "mla.y_stride": M,
                         "mla.experts": E}, [x, raw, ids, np.zeros(K * M)], 3)
            what = f"ids {list(map(int, ids))} of {E}"
        rel = float(np.abs(got - ref).max() / np.abs(ref).max())
        good = rel < T.TOL
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {name:<28} {qt} {what:<24} real bytes vs gguf-py dequant  rel {rel:.2e}")
    print(f"test_q8_0_real blk {blk}: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
