"""Run the frozen one-shot T008 D002 official-test diagnostic."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.run_t008_dev_diagnostic import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "more" / "t008_official_occlusion.yml",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args().config))
