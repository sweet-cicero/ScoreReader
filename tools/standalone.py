"""Start the packaged desktop, command line, or a batch worker."""
from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import sys


def main() -> int:
    if getattr(sys, 'frozen', False):
        assets = Path(sys._MEIPASS)
        tools = str(assets / 'bin')
        os.environ['PATH'] = os.pathsep.join(dict.fromkeys([tools, *filter(None, os.get_exec_path())]))
        os.environ.setdefault('TESSDATA_PREFIX', str(assets / 'tessdata'))
        # Only the reader needs PDF font substitution. Keep the desktop display settings.
        config = assets / 'fonts' / 'fonts.conf'
        if len(sys.argv) > 1 and config.is_file():
            os.environ.setdefault('FONTCONFIG_FILE', str(config))
    if len(sys.argv) == 1 or sys.argv[1] == '--desktop-worker':
        from scorereader.desktop import main as start
    else:
        from scorereader.cli import main as start
    return start()


if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main())
