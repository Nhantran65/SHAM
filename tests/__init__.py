"""
Test suite for SHAM project

Tests core modules, metrics, utilities, and pipelines to ensure
functionality is preserved after migration from Grad-SHAP to SHAM.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

__version__ = "1.0.0"
