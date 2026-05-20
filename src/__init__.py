"""rbeesec package

Minimal package file so the project can be installed by Poetry.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"

def hello() -> str:
    """Return a short greeting for sanity checks."""
    return "rbeesec: hello"
