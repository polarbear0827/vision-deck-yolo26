# Vision Deck is distributed under the AGPL-3.0 license.
"""Fetch exactly the seven local YOLO26 medium weights used by Vision Deck."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from vision_deck.engine import TASKS


def main() -> int:
    """Download Vision Deck weights once, then place them in a portable directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("weights"))
    args = parser.parse_args()
    destination = args.destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)

    for name in dict.fromkeys(config["weight"] for config in TASKS.values()):
        model = YOLO(name)
        source = Path(model.ckpt_path).resolve()
        target = destination / name
        if source != target:
            target.write_bytes(source.read_bytes())
        print(f"Ready: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
