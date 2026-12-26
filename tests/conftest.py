import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import configure_environment
configure_environment()
sys.path.insert(0, str(ROOT / 'submissions/run_986470_challenger'))
