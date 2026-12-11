"""Use the shared evaluation logic with a separate L4 results ledger."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import evaluate


if __name__ == '__main__':
    evaluate.RESULTS_TSV = ROOT / 'results_l4_extra.tsv'
    evaluate.main()
