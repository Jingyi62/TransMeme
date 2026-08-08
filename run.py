#!/usr/bin/env python3
"""Run the TransMeme release-candidate pipeline from the repository root."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    from core.main import main
    sys.exit(main())
