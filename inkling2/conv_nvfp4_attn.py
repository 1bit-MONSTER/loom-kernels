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
"""cl-nvfp4 (engine#3333) SPEED ARM: re-quantize Inkling-2-Mini's BF16 attention matrices (+ the output head) from the
PUBLISHED checkpoint to NVFP4, for the Loom card's dense NVFP4 kernels. Runs on ryzen (fleet rule: quantization off the
box); BF16 rows stream in from strixhalo over ssh (st_slice.py, stdlib), the packed GGUF streams back over ssh, so
neither side writes a BF16 copy to disk. RAM: row chunks, < 2 GB.

Per tensor, one blob (GGUF tensor of type I8, named `nvfp4.<gguf name>`):
  64-byte header: f32 global scale, u32 rows, u32 k, u32 magic 0x34465056 ('VPF4'), zero padding
  then rows x (k/64) ggml block_nvfp4 (4 UE4M3 scales, 32 bytes of E2M1 codes: low nibble = j, high = j+8 per 16).
  value = kvalues_fp4[code] * ue4m3_half(scale) * global   (ggml convention: kvalues = 2*E2M1, ue4m3 decode * 0.5)
Quantizer: global = amax / (6*448) (modelopt NVFP4 convention); per 16-value group the UE4M3 scale is the best of the
3 representable values around amax/6/global by squared error; codes = nearest E2M1.
Layout check: the first 64 rows of each tensor are compared with the card GGUF's Q8_0 copy (rel L2 must be ~5e-3; a
wrong name map or row order gives O(1)).
usage: conv_nvfp4_attn.py <out path on strixhalo> [--layers 0-23] [--head] [--dry]"""
import os, struct, subprocess, sys, time
import numpy as np

HF = os.environ.get("INK_HF", "/data/dev/cl-inkling/hf/Inkling-2-Mini/model-00001-of-00001.safetensors")
GGUF = os.environ.get("INK_GGUF", "/data/dev/cl-inkling/cards/dsweep/d3/parameter/Inkling-2-Mini-UD-Q4_K_XL.gguf")
SLICE = os.environ.get("INK_SLICE", "/data/dev/cl-nvfp4/st_slice.py")
MAP = [("attn_q", "wq_du"), ("attn_k", "wk_dv"), ("attn_v", "wv_dv"), ("attn_rel", "wr_du"),
       ("attn_gate", "gate_attn"), ("attn_output", "wo_ud")]
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
# UE4M3 table (raw value, no 0.5): bytes 0..126 (0x7F = NaN, excluded)
UB = np.arange(127)
_e, _m = (UB >> 3) & 15, UB & 7
URAW = np.where(_e == 0, _m * 2.0 ** -9, (1 + _m / 8.0) * 2.0 ** (_e - 7))
ORDER = np.argsort(URAW); USORT = URAW[ORDER]


def ssh_read(tensor, lo, hi, k):
    p = subprocess.run(["ssh", "strixhalo", f"python3 -I {SLICE} {HF} {tensor} {lo} {hi}"], capture_output=True, check=True)
    a = np.frombuffer(p.stdout, np.uint16).astype(np.uint32) << 16
    return a.view(np.float32).reshape(hi - lo, k).astype(np.float64)


def amax_of(tensor, rows, k, step):
    m = 0.0
    for lo in range(0, rows, step):
        m = max(m, np.abs(ssh_read(tensor, lo, min(lo + step, rows), k)).max())
    return m


def quant_rows(w, g):
    """w [r, k] f64 -> (blocks bytes [r, k/64, 36], dequant [r, k])"""
    r, k = w.shape
    grp = w.reshape(r, k // 16, 16)
    target = np.abs(grp).max(2) / 6.0 / g
    i = np.clip(np.searchsorted(USORT, target), 1, len(USORT) - 2)
    best_err = None
    for d in (-1, 0, 1):
        sb = ORDER[i + d]; s = URAW[sb] * g                                  # [r, k/16]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(s[..., None] > 0, np.abs(grp) / s[..., None], 0)
        code = np.abs(x[..., None] - E2M1).argmin(-1)                          # [r, k/16, 16]
        val = np.sign(grp) * E2M1[code] * s[..., None]
        err = ((val - grp) ** 2).sum(-1)
        if best_err is None:
            best_err, best_sb, best_code, best_val = err, sb, code, val
        else:
            m = err < best_err
            best_err = np.where(m, err, best_err); best_sb = np.where(m, sb, best_sb)
            best_code = np.where(m[..., None], code, best_code); best_val = np.where(m[..., None], val, best_val)
    nib = (best_code + np.where(grp < 0, 8, 0) * (best_code > 0)).astype(np.uint8)   # sign bit 3 (code 8 = -0 avoided)
    nib = nib.reshape(r, k // 64, 4, 16)
    qs = (nib[..., :8] | (nib[..., 8:] << 4)).reshape(r, k // 64, 32)
    sc = best_sb.reshape(r, k // 64, 4).astype(np.uint8)
    return np.concatenate([sc, qs], axis=2), best_val.reshape(r, k)


def gguf_q8_rows(name, rows, k):
    """first `rows` rows of a Q8_0 tensor from the card GGUF on the box (offsets from the header copy on ryzen)"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ti", os.path.join(os.path.dirname(os.path.abspath(__file__)), "tinfo_lib.py"))
    ti = importlib.util.module_from_spec(spec); spec.loader.exec_module(ti)
    off = ti.offset(os.environ.get("INK_GGUF_HEADER", os.path.expanduser("~/tmp-cl-nvfp4/hdr/h.gguf")), name)
    nb = rows * k // 32 * 34
    p = subprocess.run(["ssh", "strixhalo", f"dd if={GGUF} bs=1M iflag=skip_bytes,count_bytes skip={off} count={nb} 2>/dev/null"],
                       capture_output=True, check=True)
    b = np.frombuffer(p.stdout, np.uint8).reshape(rows, k // 32, 34)
    d = b[:, :, :2].copy().view(np.float16).astype(np.float64); q = b[:, :, 2:].view(np.int8).astype(np.float64)
    return (q * d).reshape(rows, k)


def main():
    out = sys.argv[1]
    layers = range(24)
    if "--layers" in sys.argv:
        a, b = sys.argv[sys.argv.index("--layers") + 1].split("-"); layers = range(int(a), int(b) + 1)
    jobs = [(f"blk.{L}.{g}.weight", f"model.llm.layers.{L}.attn.{h}.weight") for L in layers for g, h in MAP]
    if "--head" in sys.argv:
        jobs.append(("output.weight", "model.llm.unembed.weight"))
    import json
    shapes = {}
    for g, h in jobs:
        p = subprocess.run(["ssh", "strixhalo", f"python3 -I {SLICE} {HF} --shape {h}"], capture_output=True, check=True, text=True)
        shapes[g] = json.loads(p.stdout)["shape"]
    sizes = {g: 64 + s[0] * s[1] // 64 * 36 for g, s in shapes.items()}
    names = [f"nvfp4.{g}".encode() for g, _ in jobs]
    # GGUF v3 header: KV general.architecture + general.alignment, tensors = 1-D I8 blobs
    def gstr(b): return struct.pack("<Q", len(b)) + b
    kv = gstr(b"general.architecture") + struct.pack("<I", 8) + gstr(b"nvfp4pack")
    kv += gstr(b"general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 64)
    infos, off = b"", 0
    for (g, _), nm in zip(jobs, names):
        infos += gstr(nm) + struct.pack("<I", 1) + struct.pack("<Q", sizes[g]) + struct.pack("<I", 24) + struct.pack("<Q", off)
        off += (sizes[g] + 63) // 64 * 64
    head = b"GGUF" + struct.pack("<IQQ", 3, len(jobs), 2) + kv + infos
    head += b"\0" * ((-len(head)) % 64)
    if "--dry" in sys.argv:
        print(f"{len(jobs)} tensors, {(len(head)+off)/1e6:.1f} MB"); return
    sink = subprocess.Popen(["ssh", "strixhalo", f"cat > {out}.part && mv {out}.part {out}"], stdin=subprocess.PIPE)
    sink.stdin.write(head)
    report = []
    for (g, h), nm in zip(jobs, names):
        t0 = time.time(); rows, k = shapes[g]; step = max(64, 2_000_000 // k)
        gs = amax_of(h, rows, k, step) / (6 * 448)
        hdr = struct.pack("<fIII", gs, rows, k, 0x34465056) + b"\0" * 48
        sink.stdin.write(hdr)
        num = den = 0.0; chk = None
        for lo in range(0, rows, step):
            w = ssh_read(h, lo, min(lo + step, rows), k)
            blk, val = quant_rows(w, gs)
            sink.stdin.write(blk.tobytes())
            num += ((val - w) ** 2).sum(); den += (w ** 2).sum()
            if lo == 0:
                chk = (w[:64], val[:64])
        sink.stdin.write(b"\0" * ((-sizes[g]) % 64))
        q8 = gguf_q8_rows(g, 64, k)
        lay = np.linalg.norm(q8 - chk[0]) / np.linalg.norm(chk[0])
        rel = (num / den) ** 0.5
        report.append((g, rows, k, gs, rel, lay))
        print(f"{g:24s} [{rows}x{k}] global {gs:.3e}  NVFP4 rel L2 {rel:.3e}  layout check vs GGUF Q8_0 {lay:.2e}  {time.time()-t0:.0f}s",
              flush=True)
        if lay > 0.05:
            sink.stdin.close(); sink.kill(); sys.exit(f"LAYOUT MISMATCH on {g}: {lay}")
    sink.stdin.close()
    assert sink.wait() == 0
    print("wrote", out)


if __name__ == "__main__":
    main()
