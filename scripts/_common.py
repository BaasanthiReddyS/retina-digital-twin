"""Command-line plumbing shared by the phase scripts."""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # scripts save figures instead of showing them
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import octtwin as ot                        # noqa: E402


def parser(description):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--olives", default=str(ot.PATHS.olives), help="OLIVES root (holds TREX_DME/ and Prime_FULL/)")
    p.add_argument("--labels", default=str(ot.PATHS.labels), help="folder with the OLIVES label tables and OCT-DME.xlsx")
    p.add_argument("--work", default=str(ot.PATHS.work), help="output folder shared by all phases")
    return p


def setup(args):
    ot.PATHS.olives, ot.PATHS.labels, ot.PATHS.work = Path(args.olives), Path(args.labels), Path(args.work)
    ot.PATHS.work.mkdir(parents=True, exist_ok=True)
    ot.seed_everything()
    return ot.PATHS.work
