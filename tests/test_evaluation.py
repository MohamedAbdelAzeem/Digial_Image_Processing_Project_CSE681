import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from evaluation.adapters.jpeg import JPEGAdapter
from evaluation.evaluator import evaluate_dataset
import pandas as pd
import pytest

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


def test_evaluation_cli_checkpoint_and_resume(tmp_path):
    from codec.inference import export_codec_checkpoint
    from models.hyperprior import build_scale_hyperprior
    from settings import ExperimentSettings

    repository = Path(__file__).resolve().parents[1]
    images = tmp_path / 'images'
    images.mkdir()
    Image.new('RGB', (193, 195), (80, 120, 150)).save(images / 'sample.png')
    checkpoint = tmp_path / 'trial' / 'checkpoints' / 'best.pt'
    checkpoint.parent.mkdir(parents=True)
    settings = ExperimentSettings(num_channels=8, latent_channels=8, device='cpu')
    model = build_scale_hyperprior(settings)
    model.update(force=True)
    export_codec_checkpoint(model, settings, checkpoint)
    output_root = tmp_path / 'results'
    command = [
        sys.executable, '-m', 'scripts.evaluate', '--image-dir', str(images),
        '--dataset-name', 'validation', '--checkpoint', str(checkpoint),
        '--jpeg-quality', '10', '50', '--repeats', '1', '--warmup', '0',
        '--output-root', str(output_root), '--plot',
    ]
    subprocess.run(command, cwd=repository, check=True, capture_output=True, text=True)
    result = Path((output_root / 'last_results_v3.txt').read_text())
    manifest = json.loads((result / 'manifest.json').read_text())
    assert manifest['checkpoints'][0]['name'] == 'trial'
    assert manifest['jpeg_qualities'] == [10, 50]
    assert 'src/evaluation/config.py' not in manifest['source']
    assert 'src/evaluation/plots.py' not in manifest['source']
    assert all(not name.startswith('src/evaluation/') for name in manifest['student_b_source'])
    for experiment in ('trial', 'jpeg-q10', 'jpeg-q50'):
        rows = pd.read_csv(result / experiment / 'per_image_results.csv')
        assert len(rows) == 1
        assert rows.loc[0, 'width'] == 193
        assert rows.loc[0, 'height'] == 195
        assert rows.loc[0, 'bpp'] == pytest.approx(8 * rows.loc[0, 'compressed_bytes'] / (193 * 195))
        assert (result / experiment / 'summary.csv').is_file()
    assert (result / 'visualization_v3' / 'psnr_db_vs_bpp.png').is_file()
    resumed = subprocess.run(command, cwd=repository, check=True, capture_output=True, text=True)
    assert 'already complete' in resumed.stdout
    assert Path((output_root / 'last_results_v3.txt').read_text()) == result

if __name__ == '__main__': unittest.main()
