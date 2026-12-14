#!/usr/bin/env python3
"""Direct entry point that avoids importing the heavyweight parent __init__.py."""
import os
import sys
from pathlib import Path

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __name__ == '__main__':
    from sota_suite.cli import main
    main()
