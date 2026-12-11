from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from PIL import Image

@dataclass
class EncodedImage:
    payload: Any
    size_bytes: int
    size_definition: str = "encoded_payload"

class CodecAdapter(ABC):
    name: str = "codec"

    @abstractmethod
    def encode(self, image: Image.Image) -> EncodedImage:
        raise NotImplementedError

    @abstractmethod
    def decode(self, encoded: EncodedImage) -> Image.Image:
        raise NotImplementedError

    def synchronize(self) -> None:
        return None

    bitstream_suffix = '.bin'

    def save_bitstream(self, encoded, path):
        if not isinstance(encoded.payload, (bytes, bytearray)):
            raise TypeError('Adapter must implement serialization for non-byte payloads')
        if len(encoded.payload) != encoded.size_bytes:
            raise ValueError('Byte count mismatch')
        path.write_bytes(encoded.payload)

    def load_bitstream(self, path):
        payload = path.read_bytes()
        return EncodedImage(payload, len(payload), self.size_definition)
