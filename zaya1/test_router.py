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
"""engine#3322: zaya_router_f32 vs zaya_oracle.moe's router (one token): r_out, the 17 probs, [expert, keep, weight].
usage: test_router.py LOOM_RUN WORKDIR"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zaya_oracle as Z  # noqa: E402
from test_cca import run  # noqa: E402


def main():
    loom_run, work = sys.argv[1], sys.argv[2]
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(33221)
    W = Z.weights(rng)
    ok = bad = 0
    cases = [("normal routing, EDA on", W, rng.standard_normal(Z.RH)),
             ("layer 0: no previous router state", W, np.zeros(Z.RH)),
             ("a dominant skip slot", dict(W, bias=np.concatenate([W["bias"][:Z.NE], [10.0]])), rng.standard_normal(Z.RH))]
    for label, Wc, r_prev in cases:
        x = Z.rmsnorm(rng.standard_normal(Z.H), Wc["post_attn_norm"])
        # oracle router (moe() with W's experts unused for the router part)
        r = x @ Wc["gate_inp"].T + Wc["gate_inp_b"] + Wc["eda"] * r_prev
        z = Z.gelu(Z.rmsnorm(r, Wc["ffn_norm"]) @ Wc["ffn_gate"].T + Wc["ffn_gate_b"])
        z = Z.gelu(z @ Wc["mlp2"].T + Wc["mlp2_b"])
        lg = z @ Wc["mlp4"].T; p = np.exp(lg - lg.max()); p /= p.sum()
        e = int(np.argmax(p[:Z.NE] + Wc["bias"][:Z.NE]))
        keep = (p[e] + Wc["bias"][e]) > (p[Z.NE] + Wc["bias"][Z.NE])
        cfg = {"z.hidden": Z.H, "z.rh": Z.RH, "z.ne1": Z.NE + 1}
        rout, probs, sel = run(loom_run, work, "zaya_router_f32", cfg,
                               [x, Wc["gate_inp"], Wc["gate_inp_b"], Wc["eda"], r_prev, Wc["ffn_norm"], Wc["ffn_gate"],
                                Wc["ffn_gate_b"], Wc["mlp2"], Wc["mlp2_b"], Wc["mlp4"], Wc["bias"], np.zeros(Z.RH),
                                np.zeros(Z.RH), np.zeros(Z.RH), np.zeros(Z.NE + 1), np.zeros(3)], (12, 15, 16))
        rel_r = float(np.abs(rout - r).max() / np.abs(r).max()); rel_p = float(np.abs(probs - p).max() / np.abs(p).max())
        good = rel_r < 1e-4 and rel_p < 1e-4 and int(sel[0]) == e and bool(sel[1]) == bool(keep) and abs(sel[2] - p[e]) < 1e-4 * max(p[e], 1e-6) + 1e-7
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {label:<36} r rel {rel_r:.1e}, probs rel {rel_p:.1e}, "
              f"sel gpu [{int(sel[0])}, {int(sel[1])}, {sel[2]:.5f}] ref [{e}, {int(keep)}, {p[e]:.5f}]")
    print(f"test_router: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
