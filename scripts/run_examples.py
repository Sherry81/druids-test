"""Run the three required examples (or every apparel product with --all) and print a summary table.

    python scripts/run_examples.py                  # polo, half-zip, shorts
    python scripts/run_examples.py --all            # every product in the asset pack
    python scripts/run_examples.py --backend replay --replay-root runs/colab   # re-postprocess
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vton.errors import VTONError  # noqa: E402
from vton.pipeline import RunConfig, derive_name, guess_category, run  # noqa: E402

ASSETS = Path("Mens_Virtual_Try_On_Assets/products")
REQUIRED = [
    ("01_men_polo/midnight_pique.png", "polo"),
    ("02_men_half_zip_midlayer/burgundy_fleece.png", "midlayer"),
    ("07_men_shorts/stone_chino.png", "shorts"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--backend", default="catvton")
    ap.add_argument("--replay-root", default=None, help="with --backend replay: root holding <name>/candidates")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seeds", default="42,7,123,2024")
    ap.add_argument("--no-parser", action="store_true")
    a = ap.parse_args()

    items = [(ASSETS / p, c) for p, c in REQUIRED]
    if a.all:
        items = [(p, guess_category(str(p))) for p in sorted(ASSETS.glob("*/*.png"))]
    rows = []
    for path, cat in items:
        name = derive_name(str(path))
        opts = {"replay_dir": str(Path(a.replay_root) / name)} if a.backend == "replay" else {}
        cfg = RunConfig(product=str(path), category=cat, out_dir=a.out, backend=a.backend, backend_opts=opts,
                        seeds=[int(s) for s in a.seeds.split(",")], use_parser=not a.no_parser)
        try:
            rep = run(cfg)
            m = rep["metrics"]
            rows.append((name, rep["status"], m["delta_e"], m["uncovered_base"], rep["alignment"]["halo_L"],
                         rep["timings_s"]["total"], "; ".join(rep["flags"])))
        except VTONError as e:
            rows.append((name, "error", None, None, None, None, str(e)))
    print("\n| product | status | dE00 | base visible | halo L | time s | flags |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / "summary.json").write_text(json.dumps(rows, indent=2))
    errors = [r for r in rows if r[1] == "error"]
    if errors:
        print(f"\n{len(errors)} run(s) FAILED:", file=sys.stderr)
        for r in errors:
            print(f"  {r[0]}: {r[-1]}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
