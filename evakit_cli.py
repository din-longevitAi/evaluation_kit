#!/usr/bin/env python3
"""
CLI entry point for the reorganized EvaKit structure.
This will progressively use the reorganized modules.
"""

import sys
import os
from pathlib import Path

# Add src to Python path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

# Try importing from new structure, fall back to old if needed
try:
    from evakit.cli.main import main
    print("✅ Using reorganized structure")
except ImportError as e:
    print(f"⚠️  Import error from reorganized structure: {e}")
    print("🔄 Falling back to original structure")
    from cli_simple import main

if __name__ == "__main__":
    main()
