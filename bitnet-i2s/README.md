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
# BitNet 2B4T on Strix Halo and RX 9070 XT

**152.34 tok/s on Strix Halo · 306.34 tok/s on RX 9070 XT**

This experimental
decoder reads Microsoft's original I2_S GGUF directly. All 11 GPU compute
kernels are generated in Loom IR for gfx1151 or gfx1201. The C++ host uses HIP to
load code objects, manage memory and launch kernels. Python handles
tokenization and the local HTTP endpoint.

## Reproduce on Linux

Use a Ryzen AI Max+ 395 with the Radeon 8060S visible as device 0, a working
ROCm development installation, Python, Bash, curl and a C++17 compiler.
The measured build used ROCm HIP 7.18, NumPy 2.3.5 and tokenizers 0.23.3.
Run in the bitnet-i2s directory. The Hugging Face release already includes both
data files. For a Git checkout, obtain them directly from Microsoft first.

```bash
hf download microsoft/bitnet-b1.58-2B-4T-gguf ggml-model-i2_s.gguf --revision a1f2f1c765812aa8af3f6eda4a313707064bba15 --local-dir .
hf download microsoft/bitnet-b1.58-2B-4T-bf16 tokenizer.json --revision 276681394656abdadb8e80e5b2c3db5e5d7fcaff --local-dir .
```

The loader verifies both SHA-256 digests. Other type-36 files may have
different layouts. Build locally from the source in this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt hrx-loom==0.2.0
export ROCM_PATH=/opt/rocm  # change to the SDK prefix containing include/hip and lib
export LD_LIBRARY_PATH="$ROCM_PATH/lib:${LD_LIBRARY_PATH:-}"
bash build.sh gfx1151  # use gfx1201 for RX 9070 XT
bash host.sh
python3 chat.py "What is the capital of Japan?"
python3 serve.py
```

The Loom compiler can also run on a separate Linux host. Copy the generated
.loom and .hsaco files to the target and run host.sh there. This is how the
measured build was produced.

```bash
curl -s http://127.0.0.1:18746/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bitnet-i2s-loom","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":32}'
```

This is a standalone decoder for single-user experiments. The current limit
is 512 tokens including output. Greedy text generation supports JSON and SSE streaming. The optional cache_prompt flag retains one request's prefix in
process memory. Omit it to invalidate reuse. For managed launch, serve.py accepts
`-m /path/model.gguf --alias user.BitNet --port 18746 --ctx-size 512`.
The matching tokenizer stays beside the worker. Registration is separate.

## Test and measure

Stop the local endpoint before running the checks. Use an idle GPU.

```bash
OPENBLAS_NUM_THREADS=1 python3 verify.py
OPENBLAS_NUM_THREADS=1 python3 check_aux.py
bash test-local.sh
python3 bench.py 10
```

The first two tests cover 330 projection and fusion comparisons across
30 layers and 17 auxiliary checks including attention up to 512 positions,
the tied output head and tied-logit selection. All passed on Strix Halo.
The HTTP test covers expected errors, repeated queries and prefix reuse.

| GPU | Loom target | Median decode | ms/token | Range (tok/s) |
| --- | --- | ---: | ---: | ---: |
| Strix Halo · Ryzen AI Max+ 395 · Radeon 8060S | gfx1151 | 152.34 tok/s | 6.56 | 152.00–153.34 |
| Radeon RX 9070 XT | gfx1201 | 306.34 tok/s | 3.26 | 283.70–307.17 |

The RX 9070 XT decoded **2.01×** as fast on this prompt. All 20 timed
runs produced the same 128 token IDs (SHA-256 prefix `63486c9c1aee`
over Python's string representation of the list). Each GPU ran one
warmup and ten greedy continuations of the Arctic story in `bench.py`,
single stream, without prefix reuse. Timing includes token selection and
host transfer and excludes prefill and the first token. These are decoder
measurements. HTTP and Lemonade routing are outside the timer.

Across 30 layers, 210 projection matrices hold 2,084,044,800 ternary
weights. At two bits per code that is 521,011,200 bytes before scales.
The complete GGUF occupies 1,187,801,280 bytes.

Microsoft trained the model. The [original GGUF](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf)
and [tokenizer](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-bf16)
are distributed under MIT. The runtime source is Apache-2.0.
See [engine issue 4892](https://github.com/1bit-MONSTER/engine/issues/4892).
