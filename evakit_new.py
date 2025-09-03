#!/usr/bin/env python3
"""
Temporary CLI entry point for the reorganized EvaKit structure.
Uses the original files with adjusted imports to test the new structure.
"""

import sys
import os
from pathlib import Path

# Add the project root to Python path so we can import modules
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import and run the original CLI
from cli_simple import main

if __name__ == "__main__":
    main()
