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
from chat import generate
import hashlib,statistics,sys
rates=[]
for i in range(1+int(sys.argv[1])):
 ids,r=generate("Write a detailed story about a ship exploring the Arctic Ocean.",128)
 assert len(ids)==128
 print(i,round(r,2),hashlib.sha256(str(ids).encode()).hexdigest()[:12],flush=True)
 if i: rates.append(r)
if rates: print('median',statistics.median(rates))
