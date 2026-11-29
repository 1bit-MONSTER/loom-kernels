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
"""cl-nvfp4 (engine#3333): replacement tensors for the WEIGHT-EQUIVALENT GGUF arms (scored with llama-perplexity vs the
shared /data/dev/inkling-ref .kld). Runs on ryzen; inputs stream from strixhalo, outputs stream back to
/data/dev/cl-nvfp4/eqv/<gguf name>.bin (raw tensor bytes in GGUF element order), plus a manifest line each.
  mxfp8: blk.20-23 ffn_gate_up_exps / ffn_down_exps as BF16 = the published MXFP8 values EXACTLY (E4M3 * 2^(s-127) has
         4 significant bits), gate/up de-interleaved like the GGUF (HF row 2i = gate i, 2i+1 = up i).
  nvfp4: attn_q/k/v/rel/gate/output (24 layers) + output.weight as F16 = arm B's NVFP4 values (blob decode * global;
         F16 rounding 2^-11 relative, << the 8.8e-2 NVFP4 error being scored).
usage: eqv_tensors.py mxfp8|nvfp4 [--only NAME]"""
import json, os, struct, subprocess, sys
import numpy as np

HF = os.environ.get("INK_HF", "/data/dev/cl-inkling/hf/Inkling-2-Mini/model-00001-of-00001.safetensors")
SLICE = os.environ.get("INK_SLICE", "/data/dev/cl-nvfp4/st_slice.py")
OUT = os.environ.get("INK_OUT", "/data/dev/cl-nvfp4/eqv")
BLOB = os.environ.get("INK_BLOB", "/data/dev/cl-nvfp4/nvfp4-attn.gguf")
KV = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float64)


def ssh_bytes(cmd):
    return subprocess.run(["ssh", "strixhalo", cmd], capture_output=True, check=True).stdout


def e4m3(b):
    b = b.astype(np.int64); s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7))
    return np.where(s == 1, -v, v)


def to_bf16_exact(x):
    u = x.astype(np.float32).view(np.uint32)
    assert not (u & 0xFFFF).any(), "value not exact in bf16"
    return (u >> 16).astype(np.uint16)


def sink(name):
    return subprocess.Popen(["ssh", "strixhalo", f"mkdir -p {OUT} && cat > {OUT}/{name}.bin.part && mv {OUT}/{name}.bin.part {OUT}/{name}.bin"],
                            stdin=subprocess.PIPE)


def mxfp8(only=None):
    for L in (20, 21, 22, 23):
        for kind, hf, rows, k in (("ffn_gate_up_exps", "w13", 2304, 2304), ("ffn_down_exps", "w2", 2304, 1152)):
            name = f"blk.{L}.{kind}.weight"
            if only and name != only: continue
            P = f"model.llm.layers.{L}.mlp.experts.{hf}_weight"
            s = sink(name)
            for e in range(128):   # one expert per read: rows*k bytes + rows*k/32 scale bytes
                w = np.frombuffer(ssh_bytes(f"python3 -I {SLICE} {HF} {P} {e} {e+1}"), np.uint8).reshape(rows, k)
                sc = np.frombuffer(ssh_bytes(f"python3 -I {SLICE} {HF} {P}_scale {e} {e+1}"), np.uint8).reshape(rows, k // 32)
                v = (e4m3(w).reshape(rows, k // 32, 32) * 2.0 ** (sc.astype(np.int64) - 127)[..., None]).reshape(rows, k)
                if kind == "ffn_gate_up_exps":
                    v = np.concatenate([v[0::2], v[1::2]])
                s.stdin.write(to_bf16_exact(v).tobytes())
            s.stdin.close(); assert s.wait() == 0
            print(json.dumps({"name": name, "type": "BF16", "type_id": 30, "dims": [k, rows, 128]}), flush=True)


def nvfp4(only=None):
    # the blob GGUF's own index (tiny header read), then each blob streamed and decoded
    hdr = ssh_bytes(f"head -c 65536 {BLOB}")
    o = [4]
    def r(fmt):
        v = struct.unpack_from(fmt, hdr, o[0]); o[0] += struct.calcsize(fmt); return v[0]
    def st():
        n = r("<Q"); v = hdr[o[0]:o[0] + n]; o[0] += n; return v.decode()
    r("<I"); nt = r("<Q"); nkv = r("<Q")
    for _ in range(nkv):
        st(); t = r("<I")
        if t == 8: st()
        else: r("<I")
    infos = []
    for _ in range(nt):
        n = st(); nd = r("<I"); dims = [r("<Q") for _ in range(nd)]; r("<I"); infos.append((n, dims[0], r("<Q")))
    base = (o[0] + 63) // 64 * 64
    for n, size, off in infos:
        name = n[len("nvfp4."):]
        if only and name != only: continue
        raw = ssh_bytes(f"dd if={BLOB} bs=1M iflag=skip_bytes,count_bytes skip={base + off} count={size} 2>/dev/null")
        g, rows, k, magic = struct.unpack_from("<fIII", raw, 0); assert magic == 0x34465056
        blk = np.frombuffer(raw, np.uint8, offset=64).reshape(rows, k // 64, 36)
        s = sink(name)
        for lo in range(0, rows, 4096):
            b = blk[lo:lo + 4096]
            sb = b[:, :, :4].astype(np.int64); e_, m_ = (sb >> 3) & 15, sb & 7
            scale = np.where((sb == 0) | (sb == 0x7F), 0.0, np.where(e_ == 0, m_ * 2.0 ** -9, (1 + m_ / 8.0) * 2.0 ** (e_ - 7)) * 0.5)
            q = b[:, :, 4:].reshape(len(b), k // 64, 4, 8)
            codes = np.concatenate([q & 15, q >> 4], axis=3)
            v = (KV[codes] * scale[..., None] * g).reshape(len(b), k)
            s.stdin.write(v.astype(np.float16).tobytes())
        s.stdin.close(); assert s.wait() == 0
        print(json.dumps({"name": name, "type": "F16", "type_id": 1, "dims": [k, rows]}), flush=True)


if __name__ == "__main__":
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    {"mxfp8": mxfp8, "nvfp4": nvfp4}[sys.argv[1]](only)
