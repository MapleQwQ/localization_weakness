"""Freeze eight balanced bank draws and the evaluator-only benign panel."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locweak.phase5_assets import archive_root, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=archive_root())
    parser.add_argument("--output-dir", type=Path, default=Path("data/phase5"))
    args = parser.parse_args()
    manifest = prepare(args.archive_root, args.output_dir)
    print(
        f"Verified {manifest['audit']['unique_source_strings']} historical strings. Assets in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
