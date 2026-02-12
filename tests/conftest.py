"""Shared pytest configuration and fixtures."""

import sys
from pathlib import Path

# Add project root to sys.path so tests can import source modules directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
