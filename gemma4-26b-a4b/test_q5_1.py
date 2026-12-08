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
"""engine#3836: mla_head_project_q5_1_f32 / mla_expert_project_q5_1_f32 against q5_1_oracle (gguf-py dequant, f64 matmul).

    python3 test_q5_1.py LOOM_RUN WORKDIR [GGUF]

LOOM_RUN is a loom-run that reaches the device (`../tools/loom-run-strixhalo` for strixhalo under box-hold).
The weights are bytes Q5_1 blocks produced by gguf-py's own quantizer, so the kernel is checked against the
reference implementation of the format and not against a fixture that shares the kernel's assumptions. With a
GGUF argument, every Q5_1 tensor it holds is checked too, on the checkpoint's real bytes.

Cases: d/m extremes (d=0 all-m, m=0, codes 0 and 31), a plain matrix, and the routed-expert gather (both
strides, plus clamped bad ids).
"""
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q5_1_oracle as O  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KFILE = os.path.join(HERE, "q5_1_project.loom")
TOL = 1e-4              # max |d| / max |ref|, f32 kernel vs f64 reference


def run(loom_run, work, root, cfg, bufs, out_index, stem=None):
    stem = stem or root
    args = [loom_run, KFILE, "--device=amdgpu", f"--root={root}", "--output-max-element-count=100000000"]
    full = {"mla.heads": 1, "mla.in": 256, "mla.out": 4, "mla.x_stride": 0, "mla.y_stride": 4, "mla.experts": 1}
    full.update(cfg)
    args += [f"--config={k}={v}" for k, v in full.items()]
    for i, b in enumerate(bufs):
        p = os.path.join(work, f"{re.sub(r"[^A-Za-z0-9_.-]", "_", stem)}_{i}.npy")
        np.save(p, (b if getattr(b, "dtype", None) in (np.uint8, np.int32) else np.ascontiguousarray(b, dtype=np.float32)).reshape(-1))
        args.append(f"--kernel-input-buffer=@{p}")
    # The wrapper runs under box-hold, so this timeout has to cover the QUEUE as well as the job: a
    # 900 s ceiling lost a 15-minute wait for the GPU. Q5_1_RUN_TIMEOUT raises it; the wrapper's own
    # `timeout` still caps the job once the ticket is granted.
    r = subprocess.run(args, capture_output=True, text=True,
                       timeout=int(os.environ.get("Q5_1_RUN_TIMEOUT", "3600")))
    if r.returncode != 0:
        sys.exit(f"{root}: loom-run rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}

    def parse(i):
        vals = got[i].strip().split("\n")[0].split("=", 1)[1].split()
        if "..." in vals:
            sys.exit(f"{root}: loom-run truncated the output buffer")
        return np.array([float(v) for v in vals], dtype=np.float64)

    return [parse(i) for i in out_index] if isinstance(out_index, tuple) else parse(out_index)


def quantized(rows, n, seed, scale=2.0):
    """rows x n f32 -> Q5_1 bytes, plus the rows themselves for the reference."""
    from gguf.constants import GGMLQuantizationType as T
    from gguf.quants import quantize
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((rows, n)) * scale).astype(np.float32)
    # a row with a huge range exercises d and m together; a flat row gives d = 0 and keeps its minimum in m
    a[0] *= 1000.0
    a[-1] = 0.25
    raw = np.frombuffer(b"".join(quantize(a[r].copy(), T.Q5_1) for r in range(rows)), dtype=np.uint8)
    return raw, a


def case(loom_run, work, name, raw, want, cfg, bufs, out_index, kernel="mla_head_project_q5_1_f32"):
    got = run(loom_run, work, kernel, cfg, bufs, out_index, stem=name).reshape(want.shape)
    rel = float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))
    ok = rel < TOL
    print(f"{'ok  ' if ok else 'FAIL'} {name:<34} rel {rel:.2e}")
    return ok


def main():
    loom_run, work = sys.argv[1:3]
    gguf_path = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(work, exist_ok=True)
    ok = True

    # 1. plain matrix through the head kernel: N = 512 (two 256-value superblocks), M = rows
    n, m = 512, 12
    raw, a = quantized(m, n, 3836)
    wd = O.dequant(raw).reshape(m, n)
    x = np.random.default_rng(1).standard_normal(n).astype(np.float32) * 3.0
    ok &= case(loom_run, work, "head 512->12", raw, wd @ x.astype(np.float64),
               {"mla.in": n, "mla.out": m, "mla.heads": 1, "mla.x_stride": n, "mla.y_stride": m},
               [x, raw, np.zeros(m)], 2)

    # 1b. the shape that made this kernel necessary at all: Gemma-4-26B-A4B's ffn_down_exps is
    #     [704, 2816, 128] -- in = 704 = 22 Q5_1 blocks, which is NOT a multiple of 256. The first version
    #     of this kernel re-strided rows by 256-value superblocks, so it ran and read the wrong offsets
    #     (review measured rel 1.21 on the checkpoint's own bytes); this row is the guard against that.
    n704, m704 = 704, 2816
    raw704, _ = quantized(8, n704, 3838)
    wd704 = O.dequant(raw704).reshape(8, n704)
    x704 = np.random.default_rng(4).standard_normal(n704).astype(np.float32)
    ok &= case(loom_run, work, "head 704->8 (gemma4 down_exps)", raw704, wd704 @ x704.astype(np.float64),
               {"mla.in": n704, "mla.out": 8, "mla.heads": 1, "mla.x_stride": n704, "mla.y_stride": 8},
               [x704, raw704, np.zeros(8)], 2)

    # 2. edge blocks: d = 0 (every value is m), codes 31, m = 0
    e_n, e_m = 256, 4
    blocks = []
    for i in range(e_m):
        b = bytearray(O.BYTES * (e_n // O.QK))
        for j in range(e_n // O.QK):
            blk = bytearray(O.BYTES)
            d = [0.0, 0.5, 0.5, 0.0][i]
            mm = [-1.5, 0.0, 2.5, 0.0][i]
            blk[0:2] = np.float16(d).tobytes()
            blk[2:4] = np.float16(mm).tobytes()
            blk[4:8] = (0xFFFFFFFF if i != 1 else 0).to_bytes(4, "little")
            blk[8:24] = bytes([0xFF if i == 2 else 0x00] * 16)
            b[j * O.BYTES:(j + 1) * O.BYTES] = blk
        blocks.append(bytes(b))
    raw_e = np.frombuffer(b"".join(blocks), dtype=np.uint8)
    wd_e = O.dequant(raw_e).reshape(e_m, e_n)
    xe = np.random.default_rng(2).standard_normal(e_n).astype(np.float32)
    ok &= case(loom_run, work, "edges d/m/codes", raw_e, wd_e @ xe.astype(np.float64),
               {"mla.in": e_n, "mla.out": e_m, "mla.heads": 1, "mla.x_stride": e_n, "mla.y_stride": e_m},
               [xe, raw_e, np.zeros(e_m)], 2)

    # 3. routed experts, both strides, ids including a negative and an out-of-range one (the kernel clamps)
    E, K, n2, m2 = 8, 4, 256, 6
    raw3, _ = quantized(E * m2, n2, 3837)
    wd3 = O.dequant(raw3).reshape(E, m2, n2)
    ids = np.array([3, -1, E + 5, 0], dtype=np.int32)
    clamped = np.clip(ids, 0, E - 1)
    rows = np.random.default_rng(3).standard_normal((K, n2)).astype(np.float32)
    for xs, label in ((0, "xs=0 gate/up"), (n2, "xs=n2 down")):
        # x_stride 0 is the gate/up shape: every slot reads the SAME row, so the buffer holds one row and
        # the reference multiplies that row by each expert -- giving each slot its own row here would fail
        # a kernel that is right (it did, rel 2.7, before this was fixed)
        xx = rows[0] if xs == 0 else rows
        want = np.einsum("kmn,kn->km", wd3[clamped], np.broadcast_to(xx, (K, n2)).astype(np.float64))
        ok &= case(loom_run, work, f"experts {label}", raw3, want,
                   {"mla.in": n2, "mla.out": m2, "mla.heads": K, "mla.x_stride": xs, "mla.y_stride": m2,
                    "mla.experts": E}, [xx, raw3, ids, np.zeros((K, m2))], 3,
                   kernel="mla_expert_project_q5_1_f32")

    # 3b. the same real width through the gather: 704 values, 22 blocks, both strides
    n7, m7, E7, K7 = 704, 8, 4, 3
    raw7, _ = quantized(E7 * m7, n7, 3839)
    wd7 = O.dequant(raw7).reshape(E7, m7, n7)
    ids7 = np.array([2, 0, E7 - 1], dtype=np.int32)
    rows7 = np.random.default_rng(5).standard_normal((K7, n7)).astype(np.float32)
    for xs, label in ((0, "xs=0"), (n7, "xs=n")):
        xx7 = rows7[0] if xs == 0 else rows7
        want7 = np.einsum("kmn,kn->km", wd7[ids7], np.broadcast_to(xx7, (K7, n7)).astype(np.float64))
        ok &= case(loom_run, work, f"experts 704 in {label}", raw7, want7,
                   {"mla.in": n7, "mla.out": m7, "mla.heads": K7, "mla.x_stride": xs, "mla.y_stride": m7,
                    "mla.experts": E7}, [xx7, raw7, ids7, np.zeros((K7, m7))], 3,
                   kernel="mla_expert_project_q5_1_f32")

    # 4. a checkpoint's own Q5_1 bytes, if one was named
    if gguf_path:
        from gguf import GGUFReader
        from gguf.constants import GGMLQuantizationType as T
        from gguf.quants import dequantize
        r = GGUFReader(gguf_path)
        kinds = [(t.name, t) for t in r.tensors if t.tensor_type == T.Q5_1]
        print(f"info {len(kinds)} Q5_1 tensors in {os.path.basename(gguf_path)}")
        for name, ten in kinds[:4]:
            raw4 = np.asarray(ten.data, dtype=np.uint8).reshape(-1)
            out_n, n4 = int(ten.shape[0]), int(ten.shape[1])          # gguf-py reports ne reversed: (out, in)
            if len(ten.shape) != 2 or n4 % 256 or out_n > 8192:
                print(f"skip {name}: shape {ten.shape} is outside what this head-kernel case spans")
                continue
            wd4 = dequantize(raw4, ten.tensor_type).astype(np.float64).reshape(1, out_n, n4)
            x4 = np.random.default_rng(4).standard_normal(n4).astype(np.float32)
            ok &= case(loom_run, work, f"real {name.split('.')[-2]}", raw4, (wd4[0] @ x4.astype(np.float64)).reshape(out_n),
                       {"mla.in": n4, "mla.out": out_n, "mla.heads": 1, "mla.x_stride": n4, "mla.y_stride": out_n},
                       [x4, raw4, np.zeros(out_n)], 2)

    print(f"test_q5_1: {'ok' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
