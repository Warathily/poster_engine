"""Double-click this file or use start.ps1. No dependency on poster_engine."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from poster_downloader.server import main

if __name__ == '__main__':
    main()
