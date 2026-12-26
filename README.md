<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# loom-kernels

[BitNet 2B4T on Strix Halo](bitnet-i2s/README.md) runs the official I2_S checkpoint with 11 Loom GPU kernels.

Our own Loom work for the 1bit engine's GPU route (owner 11-21/11-22: the GPU route is pure Loom, and every
model gets the full Loom treatment, engine#3156). The public engine routes models to loom-serve with cards
(config/loom-routes.json, config/loom-cards.json); this repository holds **our** Loom source:
kernels for architectures the loom-fun corpus has no card for, the references they are proven against, our
changes to the loom-skills port starter, and the device/gate scripts.

Licensed under the Apache License, Version 2.0 (LICENSE; third-party material in NOTICE). Created private on
2026-11-22; opened under Apache-2.0 by the owner on 2026-11-28.

| path | what | issue |
|---|---|---|
| `glm-deepseek2/` | GLM-4.7-Flash (deepseek2): absorbed-MLA attention + MoE decode kernels, Q8_0/Q4_K/Q5_K/Q6_K projections (head + expert-gather), f64 oracle, tests on random weights and on the checkpoint's own bytes | engine#3221 |
| `minicpm5/` | MiniCPM5-1B package recipe + the hand-written chat block (v2: BOS + thinking toggle) | engine#3320 |
| `minicpm4/` | MiniCPM4-8B: what the starter is missing (residual scale, longrope factors) | engine#3321 |
| `starter-patches/` | our changes to loom-fun/loom-skills' port starter (MIT), as patches against a pinned commit | #3321, #3322 |
| `tools/` | strixhalo device wrappers (box-hold, <= 45 min per ticket), the #3158 gate rows, the L4 probes | #3157, #3158 |
| `inkling2/` | Inkling-2-Mini (loom-fun card): native MXFP8 routed experts L20-23 (as published) + the NVFP4 attention/head speed arm; kernels, generators over the pinned card, BF16->NVFP4 converter, card splices, weight-equivalent GGUF arms, oracle tests | engine#3333 |
| `docs/LOOM-GATE.md` | the gate's operational form (the public definition: engine docs/loom-route.md "Gate" + #3158) | #3158 |

## Toolchain
- hrx-loom 0.2.0 wheel (engine `config/loom.config`: wheel sha256 5148f9e3…, loom-serve 9debb17f…). On ryzen:
  `~/venvs/cl-loom-hrxloom` (+ gguf, numpy, jinja2). On the appliance: the wheel unpacked at /data/dev/cl-loom/hrxloom.
- ryzen RX 9070 XT (gfx1201): `IREE_HAL_AMDGPU_LIBHSA_PATH=~/sdk-gfx1201-devel/lib/libhsa-runtime64.so`; loom-serve also needs
  memlock raised (`sudo -n prlimit --pid $$ --memlock=unlimited:unlimited`).
- strixhalo (gfx1151): everything through `tools/sh-hold` (box-hold, refuses tickets > 2700 s), as root via `sudo -n`,
  `IREE_HAL_AMDGPU_LIBHSA_PATH=/opt/rocm-therock/lib/libhsa-runtime64.so.1`.

## Rules carried over
- Kernels trust the host about format and size: always select a K-quant kernel from the tensor's **own** type and check
  its byte count before launch (a hard-coded format read past a buffer and MODE2-reset the strixhalo GPU, 2026-11-22).
- buffer.view offsets are **bytes**; `scalar.expf`/`sinf`/`cosf` need `<afn>`; range-reduce rope angles before afn trig.
- loom-fun cards and loom-skills are MIT by Jeremy Fowers and Daniel Holanda: credit them; patches stay patches against
  their pinned commit; never copy from loom-dev (no licence). Never publish anything from here.
