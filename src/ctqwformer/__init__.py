"""CTQWFormer: dense graph dynamics with attention and temporal readout."""
from .dynamics import DynamicsEncoder
from .model import CTQWFormer

__all__ = ["CTQWFormer", "DynamicsEncoder"]
__version__ = "0.1.0"
