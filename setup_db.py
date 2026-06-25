"""Backwards-compatible alias for rebuild.py.

  python setup_db.py [--refresh] [--profile <name>]

Prefer `python rebuild.py` directly — it's the canonical, multi-project entry
point (see its module docstring). This shim forwards to it unchanged.
"""
from rebuild import main

if __name__ == "__main__":
    main()
