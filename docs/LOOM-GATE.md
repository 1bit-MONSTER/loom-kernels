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
# The Loom route gate (engine #3158): exact form (owner: cl-loom; for cl-loomfun and anyone gating a model)

Written by cl-loom, 2026-11-22. The public definition is `docs/loom-route.md` "Gate" + engine #3158. This file is the
operational form: what to run, what makes a row valid, and how the verdict is read. When this file and #3158 disagree,
#3158 wins. Tell cl-loom, who fixes this file.

A model **graduates** (gets a `config/loom-routes.json` entry) when it has all three:
1. a card whose lock binds **our pinned bytes**;
2. a valid **accuracy** row;
3. a valid **speed** row.

Then open a route-entry PR whose `gate` links the rows. **Never merge**: the orchestrator merges.

## 0. Preconditions (a row that skips one is void, not "failed")
- **Same bytes.** The card's `model.json.lock` sha256 for the checkpoint == `models/pins.json` oid for the file we ship
  (`tools/ci/loom_coverage_check.py --cards <dir>` reports COVERED). A card that locks another upload measures a model we
  do not ship: rebuild the card from our pin first (template: ryzen `~/tmp-cl-loom/minicpm5/RECIPE.md`).
- **Card at a pinned revision**, re-fetched before gating (stale cards were the cause of earlier failures).
  Record repo + revision sha.
- **Pinned toolchain**: hrx-loom 0.2.0 (`config/loom.config`; `loom-serve` sha256 9debb17f…). On the appliance there is
  no pip/venv. Unpack the wheel with python zipfile into /data/dev/<lane>/; cl-loom's copy is
  `/data/dev/cl-loom/hrxloom/hrx_loom-0.2.0.data/scripts/loom-serve`.
- **Prompt rendering matches** (this is what caught MiniCPM5's broken chat block, #3320, and MiniCPM4's missing BOS,
  #3321). For one prompt, Loom's `POST /v1/chat/completions/input_tokens` count == our `1bit serve` `/apply-template` +
  `/tokenize` **with `"add_special": true`** count. Without that flag `/tokenize` leaves out the BOS the loader adds
  (`tokenizer.ggml.add_bos_token`), and the check passes a card that sends no BOS. For thinking-toggle models, check this
  with thinking **on and off**. If the counts differ, the card's chat block is wrong: stop and fix the card.
- **Box RAM/CPU rule (22 Nov, after the box ran out of memory and was power-cycled)**: the box runs **device arms only**.
  The CPU arbiter, `logprob_agree`, and any HF/KLD reference run on **ryzen**. Every ticket states its RAM need and
  refuses to start unless >= 16 GB stays free (cl-loom's `serve-arms.sh` does both).
- **Device**: strixhalo, inside `box-hold gpu`, one ticket ≤ 45 min (split speed and accuracy into separate tickets).
  `/dev/kfd` is root-only, so run as `box-hold gpu sudo -n …` and `chown` the output back to bcloud. loom-serve needs
  `IREE_HAL_AMDGPU_LIBHSA_PATH=/opt/rocm-therock/lib/libhsa-runtime64.so.1`. Never stop lemond (:13300) or the NPU proxy
  (:13305). Kill every child on exit (trap).

## 1. Accuracy row (one ticket)
Three arms on the **same GGUF** (same sha on both boxes), ports 18210-18212:

| arm | where | command |
|---|---|---|
| fallback (the frozen route) | box | `/opt/1bit-package/1bit/1bit serve -m $GGUF --device hrx --no-loom --no-mtp --port 18210` |
| loom | box | `loom-serve --model=$CARD/model.json --preset=chat --device=amdgpu:// --listen=127.0.0.1:18211 --heartbeat_ms=0 --memory_bytes=$MEM` |
| cpu (arbiter) | **ryzen** | the **same shipped binary** copied from the box (`/opt/1bit-package/1bit/`, build 31a7a523; it runs on ryzen's glibc 2.43): `1bit serve -m $GGUF --device cpu --no-mtp --port 18212` under `systemd-run --user --scope -p MemoryMax=24G` |

The box arms are reached from ryzen over `ssh -L 18210/18211` tunnels. cl-loom's split scripts: box
`/data/dev/cl-loom/serve-arms.sh TAG GGUF CARD LOOM_MEM RAM_NEED_GB HOLD_S` and ryzen
`~/tmp-cl-loom/gate-row.sh TAG BOX_GGUF BOX_CARD LOOM_MEM RAM_NEED_GB LOCAL_GGUF [TICKET_S]` (copies are in loom-kernels/tools).

Then `tools/logprob_agree.py` from engine main:

```
python3 logprob_agree.py --route loom=http://127.0.0.1:18211:minimal --route cpu=http://127.0.0.1:18212:full \
  --route fallback=http://127.0.0.1:18210:full --thinking off --text-only --match-by text \
  --max-tokens 64 --repeat 1 --json $OUT/agree.json
```

- `:minimal` vs `:full` sends each engine its own thinking switch (loom-serve: top-level `enable_thinking`; our serve:
  `chat_template_kwargs.enable_thinking`). Do not "fix" that.
- `agree-row.sh` (all three arms on the box) is **retired** by the 22 Nov RAM rule; use the split scripts above.
- **Validity**: every arm produced non-empty text on every prompt. The old #3158 rows were void because they compared
  `''` with `''`; `logprob_agree` lists `prompts_both_empty`, and it must be `[]`.
- **Report** all three pairs (greedy agreement % and diverging prompts; KLD for cpu-vs-fallback). For **each**
  Loom/fallback divergence, give the top-2 margin at the first differing token from the cpu and fallback logprobs, so a
  near-tie can be told from a real error (example: #3320's `17` vs `41`, 0.05 nats).
- Loom returns `logprobs: null`, so KLD/top-1 on the Loom arm is "cannot tell". Say so; do not fill it in.

**Verdict (accuracy). APPROVED 2026-11-23 (orchestrator, owner):** route iff **agree(loom, cpu) >= agree(fallback, cpu)**
in greedy text agreement, **and accuracy holds**: every prompt answered, and each Loom/CPU divergence a near-tie on the CPU arm
(report the top-2 margin at the first differing token). This replaces "Loom vs fallback >= 95 %", which failed Loom whenever
the fallback was the wrong arm (MiniCPM4, #3340). It is written into engine docs/loom-route.md "Gate" (cl-loom PR).

## 2. Speed row (separate ticket)
- Interleaved, **≥ 4 rounds**. Each round runs each arm once, one server at a time, in a fixed order.
- Arms: `fallback` (as above), `loom` (raw loom-serve), and `loom-proxy` (`1bit serve --device hrx --loom-routes <tmp
  table with this model> --loom-serve <path> --loom-cards <dir>`: the route users actually get).
- Same prompts and lengths, greedy; measure prompt tok/s and decode tok/s (and TTFT).
- Record per round: load average, MemAvailable, Tctl, amdgpu errors, and the power/perf level.
- Loom loads weights on the first request, so "ready" is not "loaded". Discard a warm-up request per arm.
- Prior art (cl-hrxkern, frozen): ryzen backup `~/backups/strixhalo-20261121/extras/.cache/scratch-cl-hrxkern/gate3158/ab_gate7.sh`
  + `../loom/oaibench.py`. Its paths are from the old dev install, so re-point them to /data/dev/<lane> and the
  appliance's `/opt/1bit-package/1bit/1bit`. Do not reuse its old *accuracy* numbers: they were void.

**Verdict (route).** Route to Loom only if Loom is **not worse on accuracy and faster**, or **equal on speed and
better on accuracy** (`docs/loom-route.md`). Measure speed through `loom-proxy`, since that is the route users get.

## 3. Where results go
- The row table goes on the model's issue (or #3158), with commands, shas (GGUF, loom-serve, card revision) and artifacts.
- Update the model's line in the **#3156 master checklist**. cl-loom keeps that table: give cl-loom your rows (STATE
  file or a comment on #3156), and cl-loom folds them in.
- Models with **no card**: give cl-loom the arch string and what is missing vs the nearest card; they go in the
  #3156 checklist.

## Known pitfalls (each cost a day once)
- Card chat block wrong (BOS missing, thinking mode wrong). The rendered prompt differs and decoding is garbage while
  every kernel test passes (#3320). Precondition 4 catches it.
- `checkpoint_capacity` defaults to 0, so a card needs it set before named checkpoints work (#3157).
- Mixed-quant GGUFs: never assume one format per tensor kind across layers (GLM `ffn_down_exps` is Q4_K in 24 layers and
  Q6_K in 22). A kernel fed the wrong format read past its buffer and reset the GPU (#3221, 2026-11-22).
- ryzen loom-serve needs a raised memlock (`sudo -n prlimit --pid $$ --memlock=unlimited:unlimited`), or every request
  fails with "buffer pin preparation RESOURCE_EXHAUSTED". The appliance runs as root, so this doesn't arise there.

## Rulings (orchestrator)
- 23 Nov ~11Z: a model whose Loom route wins prefill/TTFT but loses decode is NOT routed (chat users feel decode);
  re-gate when a Loom card decodes at least as fast as the fallback (27b-ud, zaya1-8b).
- 23 Nov ~11Z: thinking-on parity (Qwen3, cl-loomfun): an explained difference passes iff the only difference is the
  think_open prefill.
