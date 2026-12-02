"""Start the BarnacleCounter web server.

Usage:
    python scripts/run_server.py [--port 8000] [--host 127.0.0.1]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Auto-reload on file changes")
    args = parser.parse_args()

    print(f"\nBarnacleCounter → http://{args.host}:{args.port}\n")
    uvicorn.run(
        "code.app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
