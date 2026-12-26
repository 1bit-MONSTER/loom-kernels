#!/usr/bin/env bash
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
set -eu
cd "$(dirname "$0")"
python3 serve.py -m ggml-model-i2_s.gguf --alias user.BitNet --ctx-size 512 --port 18746 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
for _ in {1..60}; do
    kill -0 "$pid"
    if curl -fs http://127.0.0.1:18746/health >/dev/null; then break; fi
    sleep .25
done
kill -0 "$pid"
python3 check_api.py
