"""Step 1: download the UCI file, freeze a hashed snapshot, and make the fixed split.

    python scripts/01_get_data.py                      # download from UCI
    python scripts/01_get_data.py --from-file PATH     # use a CSV you downloaded by hand
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from observatory import data  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--from-file", type=Path, help="bank-additional-full.csv you already have")
args = p.parse_args()

if args.from_file:
    raw, source = args.from_file, f"local file: {args.from_file.name} (originally from UCI)"
else:
    raw, source = data.download(), data.config.UCI_ZIP_URL

manifest = data.freeze_snapshot(raw, source=source)
data.make_split()
print(json.dumps(json.loads(data.MANIFEST_PATH.read_text()), indent=2))
