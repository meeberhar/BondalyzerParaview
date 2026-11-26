#!/usr/bin/env python3
"""BoxViewer command line entry point.

Interactive trame view of the atoms of an ADF/AMS ``.run`` file (ball-and-stick,
CPK colors) with the BoxMaker box drawn around the subset selected in a
``densfsetup`` parameter file.  Subset atoms get cyan outlines.

Usage::

    python BoxViewer.py [path-to-.run] [path-to-densfsetup] [-p PORT] [--server]

Both positional arguments are optional; the viewer can also open files from its
toolbar.  ``--server`` starts the web server without opening a browser.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python steps_ADF_to_bondalyzer/BoxViewer.py` from anywhere in the repo.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from boxviewer.app import TRAME_AVAILABLE, run_viewer


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and launch the viewer.

    Args:
        argv: Arguments without the program name; ``None`` uses ``sys.argv``.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="BoxViewer",
        description=(
            "View the atoms of an ADF/AMS .run file with the BoxMaker box "
            "around the subset chosen in a densfsetup parameter file."
        ),
    )
    parser.add_argument(
        "runfile", nargs="?", type=Path, default=None, help="ADF/AMS .run file"
    )
    parser.add_argument(
        "setupfile",
        nargs="?",
        type=Path,
        default=None,
        help="densfsetup parameter file",
    )
    parser.add_argument(
        "-p", "--port", type=int, default=None, help="trame server port"
    )
    parser.add_argument(
        "--server",
        action="store_true",
        help="start the server without opening a browser",
    )
    args = parser.parse_args(argv)

    if not TRAME_AVAILABLE:
        print(
            "BoxViewer: trame is not installed. Run `uv sync` first.", file=sys.stderr
        )
        return 1

    run_viewer(
        run_path=args.runfile,
        setup_path=args.setupfile,
        port=args.port,
        open_browser=not args.server,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
