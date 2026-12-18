"""Prepare verified clean UIT-VSFC source splits in isolated `data/vsfc_source/`.

Usage:
    .venv/Scripts/python.exe -X utf8 -m scripts.prepare_vsfc_source
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.vsfc_ext.data import prepare_vsfc_source_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--clean-dir", default="data/clean")
    parser.add_argument("--out-dir", default="data/vsfc_source")
    args = parser.parse_args()

    manifest = prepare_vsfc_source_data(
        raw_dir=args.raw_dir,
        clean_dir=args.clean_dir,
        out_dir=args.out_dir,
        check_cross_domain=True,
    )
    print(
        f"PASS data/vsfc_source ready | "
        f"train={manifest['splits']['train']['clean_rows']} {manifest['splits']['train']['label_counts']} | "
        f"dev={manifest['splits']['dev']['clean_rows']} {manifest['splits']['dev']['label_counts']} | "
        f"test_ref={manifest['test_clean_reference']['rows']} | "
        f"cross_domain_overlap={manifest['cross_domain_overlap_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
