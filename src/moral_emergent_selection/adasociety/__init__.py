"""
AdaSociety environment wrapper and utilities.
"""

# Import the core AdaSociety components
import sys
import os

# Add the project directory to the path for imports
adasociety_path = os.path.join(os.path.dirname(__file__), 'project')
if adasociety_path not in sys.path:
    sys.path.insert(0, adasociety_path)

from .environment_wrapper import AdaSocietyWrapper

__all__ = ["AdaSocietyWrapper"]