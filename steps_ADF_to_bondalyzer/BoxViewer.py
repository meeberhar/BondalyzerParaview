#!/usr/bin/env python3
"""BoxViewer command line entry point.

Interactive view of the atoms of an ADF/AMS ``.run`` file (ball-and-stick,
CPK colors) with the BoxMaker box drawn around the subset selected in a
``densfsetup`` parameter file.  Subset atoms get cyan outlines.

With trame installed, this starts a web app (vtk.js renders in the browser).
Without trame (e.g. under ParaView's ``pvpython``), it falls back to a native
desktop VTK window; ``--native`` forces that window even when trame exists.

Usage::

    python BoxViewer.py [path-to-.run] [path-to-densfsetup]
                        [-p PORT] [--server] [--native]

Both positional arguments are optional in web mode (files can be opened from
the toolbar) and required in native mode.  ``--server`` starts the web server
without opening a browser.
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
    parser.add_argument(
        "--native",
        action="store_true",
        help="force the native desktop VTK window (no trame/web server)",
    )
    args = parser.parse_args(argv)

    if args.native or not TRAME_AVAILABLE:
        if not TRAME_AVAILABLE and not args.native:
            print(
                "[BoxViewer] trame not installed; falling back to the native "
                "VTK window."
            )
        from boxviewer.native import run_native_window

        return run_native_window(args.runfile, args.setupfile)

    run_viewer(
        run_path=args.runfile,
        setup_path=args.setupfile,
        port=args.port,
        open_browser=not args.server,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
