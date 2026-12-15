import argparse
import os
from pathlib import Path

import uvicorn

from .api import create_app


def main():
    parser = argparse.ArgumentParser(description="WDV3 Dataset Manager")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.getenv("LOCALAPPDATA", Path.home())) / "WDV3/Manager",
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.data), host="127.0.0.1", port=args.port, access_log=False
    )


if __name__ == "__main__":
    main()
