"""Writes the DVRef expressions of every split to data/dvref/<split>.jsonl (needs scripts/prepare_dronevehicle.py)."""

import collections
import json
import os

from skyground_vla.data import dvref

os.makedirs(dvref.OUT, exist_ok=True)
for split in dvref.SPLITS:
    rows = dvref.generate(split)
    with open(os.path.join(dvref.OUT, f"{split}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    types = collections.Counter(r["type"] for r in rows)
    light = collections.Counter(r["illumination"] for r in rows)
    print(f"{split}: {len(rows)} expressions; {dict(types)}; {dict(light)}")
