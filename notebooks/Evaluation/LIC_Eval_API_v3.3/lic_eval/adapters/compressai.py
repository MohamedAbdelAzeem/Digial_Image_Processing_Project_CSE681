import numpy as np
import json, base64
from PIL import Image
import torch
from .base import CodecAdapter, EncodedImage

class CompressAIAdapter(CodecAdapter):
    bitstream_suffix = ".ca.json"
    size_definition = "compressai_entropy_strings_only"
    def __init__(self, model, device: str = "cpu", name: str = "compressai-model"):
        self.model = model.to(device).eval()
        self.device = device
        self.name = name

    def _to_tensor(self, image: Image.Image):
        array = np.array((image if image.mode == "RGB" else image.convert("RGB")), copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0

    def encode(self, image: Image.Image) -> EncodedImage:
        x = self._to_tensor(image)
        h, w = x.shape[-2:]
        x = torch.nn.functional.pad(x, (0, (-w)%64, 0, (-h)%64))
        with torch.no_grad():
            encoded = self.model.compress(x)
        strings = encoded["strings"]
        nbytes = sum(len(stream) for group in strings for stream in group)
        return EncodedImage(
            {"strings": strings, "shape": encoded["shape"], "original_size": [h,w]},
            nbytes,
            "compressai_entropy_strings_only",
        )

    def decode(self, encoded: EncodedImage) -> Image.Image:
        with torch.no_grad():
            decoded = self.model.decompress(encoded.payload["strings"], encoded.payload["shape"])
            x_hat = decoded["x_hat"].clamp(0, 1).squeeze(0).cpu()
        h,w = encoded.payload["original_size"]
        x_hat = x_hat[:, :h, :w]
        array = (x_hat.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(array, mode="RGB")

    def synchronize(self) -> None:
        if str(self.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def save_bitstream(self, encoded, path):
        p = encoded.payload
        strings = p['strings']
        if sum(len(s) for g in strings for s in g) != encoded.size_bytes:
            raise ValueError('Entropy byte count mismatch')
        path.write_text(json.dumps({'strings': [[base64.b64encode(s).decode('ascii') for s in g] for g in strings], 'shape': list(p['shape']), 'original_size': p['original_size']}))

    def load_bitstream(self, path):
        p = json.loads(path.read_text())
        p['strings'] = [[base64.b64decode(s, validate=True) for s in g] for g in p['strings']]
        return EncodedImage(p, sum(len(s) for g in p['strings'] for s in g), self.size_definition)
