import tempfile, unittest
from pathlib import Path
from PIL import Image
from lic_eval.adapters.jpeg import JPEGAdapter
from lic_eval.evaluator import evaluate_dataset
import pandas as pd

class RegressionTests(unittest.TestCase):
    def test_jpeg_roundtrip_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            paths = [root/'a.png',root/'b.png']
            for p in paths: Image.new('RGB',(192,192),(80,120,150)).save(p)
            adapter = JPEGAdapter(50)
            out = root/'results'
            first,_ = evaluate_dataset(paths[:1],adapter,out,1,0)
            second,_ = evaluate_dataset(paths,adapter,out,1,0)
            self.assertEqual(len(second),2)
            self.assertAlmostEqual(first.iloc[0].encode_time_ms, second.iloc[0].encode_time_ms, places=9)
            stream = out/'bitstreams/a.png.jpg'
            encoded = adapter.load_bitstream(stream)
            self.assertEqual(encoded.size_bytes,stream.stat().st_size)
            self.assertEqual(adapter.decode(encoded).size,(192,192))
            self.assertAlmostEqual(second.iloc[0].bpp,8*encoded.size_bytes/(192*192))
            stream.unlink()
            final,_ = evaluate_dataset(paths,adapter,out,1,0)
            self.assertTrue(stream.exists())
            self.assertEqual(len(final),2)

if __name__ == '__main__': unittest.main()
