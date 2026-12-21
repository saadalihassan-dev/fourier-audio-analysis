import sys
from pathlib import Path

# Make the fourier_audio package importable regardless of how pytest
# was invoked (repo root is the parent of this tests/ directory).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
