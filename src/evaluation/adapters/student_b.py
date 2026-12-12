"""Adapter for the CSE681 project's serialized SH01 codec (CPU)."""
from pathlib import Path
import sys
from PIL import Image
from .base import CodecAdapter, EncodedImage


class StudentBAdapter(CodecAdapter):
    bitstream_suffix = '.sh01'
    name = 'student-b-scale-hyperprior'
    size_definition = 'sh01_complete_bitstream_including_header'

    def __init__(self, checkpoint_path, project_root):
        src = Path(project_root).resolve() / 'src'
        if not (src / 'codec' / 'inference.py').is_file():
            raise FileNotFoundError(f'Codec source not found: {src}')
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(checkpoint_path)
        sys.path.insert(0, str(src))
        from codec import inference
        if Path(inference.__file__).resolve() != src / 'codec' / 'inference.py':
            raise ImportError('Conflicting codec module; use a fresh Python process')
        self._codec = inference
        self.model, self.settings = inference.load_codec(checkpoint_path)

    def encode(self, image: Image.Image) -> EncodedImage:
        stream = self._codec.encode_image(self.model, (image if image.mode == 'RGB' else image.convert('RGB')))
        return EncodedImage(stream, len(stream), self.size_definition)

    def decode(self, encoded: EncodedImage) -> Image.Image:
        return self._codec.decode_image(self.model, encoded.payload).convert('RGB')
