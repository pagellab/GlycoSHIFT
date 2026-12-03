from __future__ import annotations

import argparse
import logging
import sys

from PySide6.QtWidgets import QApplication

from glycoshift.gui.main_window import MainWindow


def _configure_logging(*, verbose: bool, log_level: str | None) -> None:
    if log_level:
        level = getattr(logging, log_level.upper(), logging.INFO)
    else:
        level = logging.INFO if verbose else logging.WARNING

    logging.basicConfig(
        level=level,
        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(prog="glycoshift", add_help=True)
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose console logging (INFO level).",
    )
    p.add_argument(
        "--log-level",
        default=None,
        help="Set log level (e.g. DEBUG, INFO, WARNING). Overrides --verbose.",
    )
    return p.parse_known_args(argv)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    args, qt_args = _parse_args(argv)
    _configure_logging(verbose=bool(args.verbose), log_level=args.log_level)

    # Let Qt keep any unknown flags it may understand.
    app = QApplication([sys.argv[0], *qt_args])
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
