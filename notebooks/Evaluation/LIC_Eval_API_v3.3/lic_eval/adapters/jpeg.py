from io import BytesIO
from PIL import Image
from .base import CodecAdapter, EncodedImage

class JPEGAdapter(CodecAdapter):
    bitstream_suffix = ".jpg"
    size_definition = "actual_jpeg_file_bytes"
    def __init__(self, quality: int = 50, name: str | None = None):
        if not 1 <= quality <= 95:
            raise ValueError("JPEG quality must be between 1 and 95")
        self.quality = quality
        self.name = name or f"jpeg-q{quality}"

    def encode(self, image: Image.Image) -> EncodedImage:
        buffer = BytesIO()
        (image if image.mode == "RGB" else image.convert("RGB")).save(buffer, format="JPEG", quality=self.quality)
        data = buffer.getvalue()
        return EncodedImage(data, len(data), "actual_jpeg_file_bytes")

    def decode(self, encoded: EncodedImage) -> Image.Image:
        with Image.open(BytesIO(encoded.payload)) as image:
            image.load()
            return image.convert("RGB").copy()
