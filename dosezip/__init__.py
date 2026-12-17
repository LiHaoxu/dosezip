"""DoseZip: noise-aware GPU compression for synchrotron and X-ray detector data."""
from .codec import METHODS, compress, compress_lossless, decompress, info
from .noise import NoiseModel, calibrate, dose_loss, k_for_dose_loss

__version__ = '0.1.0'
__all__ = ['NoiseModel', 'calibrate', 'compress', 'compress_lossless', 'decompress', 'info', 'dose_loss', 'k_for_dose_loss', 'METHODS']
