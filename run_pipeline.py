"""Run the TieLine pipeline end to end: python run_pipeline.py [--from STAGE] [--no-notebook]"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from src import cost, download, maps, prepare, routing, sites, validate
from src.common import PATHS, get_logger, load_config

log = get_logger("pipeline")

STAGES = [
    ("download", download.run),
    ("prepare", prepare.run),
    ("cost", cost.run),
    ("sites", sites.run),
    ("routing", routing.run),
    ("validate", validate.run),
    ("maps", maps.run),
]


def execute_notebook() -> None:
    nb = PATHS.root / "notebooks" / "analysis.ipynb"
    log.info("executing %s", nb.relative_to(PATHS.root))
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=900", str(nb)], check=True, cwd=PATHS.root)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="start", choices=[s for s, _ in STAGES], default="download")
    ap.add_argument("--no-notebook", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    PATHS.ensure()
    names = [s for s, _ in STAGES]
    for name, fn in STAGES[names.index(args.start):]:
        t = time.time()
        log.info("=== stage: %s ===", name)
        fn(cfg)
        log.info("=== %s done in %.0f s ===", name, time.time() - t)
    if not args.no_notebook:
        execute_notebook()
    log.info("pipeline complete")


if __name__ == "__main__":
    main()
