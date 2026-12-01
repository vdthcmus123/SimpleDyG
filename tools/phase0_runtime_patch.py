"""Minimal, auditable patch of the dual runtime (SHA e6e61428...) to add Hepth and MMConv.

Only three kinds of change, each asserted to apply exactly once:
1. two new entries in SPECS / PAPER (hyper-parameters from the authors' train_seed_*.sh at
   commit fa0dc82; paper numbers from Table 2/4);
2. per-dataset split offsets. MMConv ("dialog") is built by csv2resources.py with
   train <= T-4, val = T-2, test = T (every second slot is a system turn), while UCI/ML/Hepth use
   train <= T-2, val = T-1. The runtime hard-coded the latter in four places;
3. nothing else. Existing UCI/ML behaviour is unchanged because the defaults equal the old constants.

Deviation to report: the authors initialise Hepth node embeddings from word2vec features of the
abstracts (node_features.npy), which is NOT in the public repository. The runtime never loads
features, so Hepth runs here use randomly initialised embeddings ("no-feature" Hepth).

Usage: python tools/phase0_runtime_patch.py tools/kaggle_pipeline_dual.py out.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

BASE_SHA = "e6e6142856ea68e46feba431bdfbf9748380818caffaa37c604745af7d972ab8"

REPLACEMENTS = [
    # 1. SPECS / PAPER
    ("    'ML_10M_13': dict(raw='movie', timestamp=12, layers=2, heads=4, dim=128, batch=64, lr=1e-5),\n}\n",
     "    'ML_10M_13': dict(raw='movie', timestamp=12, layers=2, heads=4, dim=128, batch=64, lr=1e-5),\n"
     "    # Phase 0 additions (train_seed_hepth.sh / train_seed_dialog.sh at fa0dc82)\n"
     "    'hepth': dict(raw='hepth', timestamp=11, layers=12, heads=2, dim=256, batch=32, lr=1e-4),\n"
     "    'dialog': dict(raw='dialog', timestamp=15, layers=2, heads=2, dim=256, batch=32, lr=1e-4,\n"
     "                   val_offset=2, train_offset=4),\n}\n"),
    ("    'ML_10M_13': {'full': (.138, .009, .131, .008), 'same_time': (.147, .001, .139, .001), 'no_time': (.117, .062, .111, .059)},\n}\n",
     "    'ML_10M_13': {'full': (.138, .009, .131, .008), 'same_time': (.147, .001, .139, .001), 'no_time': (.117, .062, .111, .059)},\n"
     "    'hepth': {'full': (.035, .014, .013, .006), 'same_time': (.046, .009, .017, .004), 'no_time': (.045, .007, .018, .003)},\n"
     "    'dialog': {'full': (.184, .012, .169, .010), 'same_time': (.240, .031, .212, .025), 'no_time': (.260, .019, .237, .016)},\n}\n"),
    # 2. split offsets (defaults reproduce the previous constants)
    ("        expected = spec['timestamp'] - (split == 'val')\n",
     "        expected = spec['timestamp'] - (spec.get('val_offset', 1) if split == 'val' else 0)\n"),
    ("        assert len(output_time) == 1 and output_time[0] <= spec['timestamp'] - 2\n",
     "        assert len(output_time) == 1 and output_time[0] <= spec['timestamp'] - spec.get('train_offset', 2)\n"),
    ("    target_bin = ds['spec']['timestamp'] - (split == 'val')\n",
     "    target_bin = ds['spec']['timestamp'] - (ds['spec'].get('val_offset', 1) if split == 'val' else 0)\n"),
    ("    train = ds['raw'][ds['raw'].timestamp <= ds['spec']['timestamp']-2].copy()\n",
     "    train = ds['raw'][ds['raw'].timestamp <= ds['spec']['timestamp']-ds['spec'].get('train_offset', 2)].copy()\n"),
    ("    for bin_id in [maximum-1, maximum]:\n",
     "    for bin_id in [maximum-ds['spec'].get('val_offset', 1), maximum]:\n"),
]


def patch(source: str) -> str:
    if hashlib.sha256(source.encode()).hexdigest() != BASE_SHA:
        raise ValueError("unexpected base runtime; refusing to patch")
    for old, new in REPLACEMENTS:
        if source.count(old) != 1:
            raise ValueError(f"patch anchor found {source.count(old)} times: {old[:60]!r}")
        source = source.replace(old, new)
    return source


if __name__ == "__main__":
    src = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = patch(src)
    Path(sys.argv[2]).write_text(out, encoding="utf-8", newline="\n")
    print("patched SHA-256:", hashlib.sha256(out.encode()).hexdigest())
