"""CPU interpreter used by the benchmark verifiers."""
import os, sys
from pathlib import Path

CPU_PYTHON = Path(os.environ.get("GAPCRIT_CPU_PYTHON", sys.executable))
CPU_LIBRARY_PATH = os.environ.get("EDP_EXTERNAL_CPU_LIBRARY_PATH", "")
