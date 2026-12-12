from .base import CodecAdapter, EncodedImage
from .jpeg import JPEGAdapter

__all__ = [
    "CodecAdapter",
    "EncodedImage",
    "JPEGAdapter",
]

__all__ += ['CompressAIAdapter', 'StudentBAdapter']
def __getattr__(name):
    if name == 'CompressAIAdapter':
        from .compressai import CompressAIAdapter
        return CompressAIAdapter
    if name == 'StudentBAdapter':
        from .student_b import StudentBAdapter
        return StudentBAdapter
    raise AttributeError(name)
