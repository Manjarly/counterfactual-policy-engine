"""
CLI script to launch the FastAPI Real-Time Dispatch and Causal Inference Service.
"""

import argparse
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main():
    parser = argparse.ArgumentParser(description="Start Counterflow FastAPI Service")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address")
    parser.add_argument("--port", type=int, default=8000, help="Port")
    parser.add_argument("--reload", action="store_true", help="Auto reload on code changes")
    args = parser.parse_args()

    print(f"🚀 Starting Counterflow Real-Time Server on http://{args.host}:{args.port}")
    uvicorn.run("counterflow.streaming.server:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
