#!/usr/bin/env python3
"""Print the result path of campaign-C (ICL) labels, resolved exactly as tools/campaign_status.py does.

  icl_output.py <results_root> <label> [<label> ...]    one "<label> <path>" line per known label

Used by scripts/colab/vm_run.sh to move an ICL task's resumable prediction journal
(<path>.progress/) between Colab VMs as one <path>.progress.tar on the HF dataset (D-079).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.icl.naming import icl_result_filename  # noqa: E402
from tools.campaign_status import commands  # noqa: E402


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    results_root, wanted = sys.argv[1], set(sys.argv[2:])
    for cmd in commands("C", results_root):
        if cmd["label"] not in wanted:
            continue
        flags, values = {}, iter(cmd["argv"][3:])
        for flag in values:
            if flag != "--skip-if-complete":
                flags[flag[2:].replace("-", "_")] = next(values)
        name = icl_result_filename(flags["model_name"], int(flags["num_examples"]),
                                   flags.get("selection_method", "random"),
                                   demo_seed=int(flags["demo_seed"]) if "demo_seed" in flags else None,
                                   prompt_version="v2", non_default=True)
        print(cmd["label"], Path(flags["results_dir"]) / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
