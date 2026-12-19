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
        '--output-root', str(output_root), '--plot', '--lock-file', str(tmp_path / 'evaluation.lock'),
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


def test_evaluation_worker_waits_for_previous_process(tmp_path):
    from filelock import FileLock

    repository = Path(__file__).resolve().parents[1]
    images = tmp_path / 'images'
    images.mkdir()
    Image.new('RGB', (193, 195), (80, 120, 150)).save(images / 'sample.png')
    lock_path = tmp_path / 'evaluation.lock'
    command = [
        sys.executable, '-m', 'scripts.evaluate', '--image-dir', str(images),
        '--jpeg-quality', '50', '--repeats', '1', '--warmup', '0',
        '--output-root', str(tmp_path / 'results'), '--lock-file', str(lock_path),
    ]
    process = None
    try:
        with FileLock(str(lock_path), timeout=0):
            process = subprocess.Popen(
                command, cwd=repository, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
            )
            assert 'Waiting for any previous evaluation' in process.stdout.readline()
            with pytest.raises(subprocess.TimeoutExpired):
                process.wait(timeout=1)
        output, _ = process.communicate(timeout=90)
        assert process.returncode == 0, output
        assert 'EVALUATION PASS' in output
    finally:
        if process is not None and process.returncode is None:
            process.kill()
            process.wait()

@pytest.mark.parametrize(('problem', 'match'), [
    ('duplicate', 'duplicate image'), ('dimension', 'Image dimensions'),
    ('count', 'Invalid byte count'), ('bpp', 'inconsistent BPP'),
    ('size', 'size definition'), ('nonfinite', 'Nonfinite PSNR'), ('missing', 'incomplete image coverage'),
])
def test_rd_point_rejects_bad_rows_even_with_summary(tmp_path, problem, match):
    from evaluation.rd_results import read_rd_point

    point = tmp_path / 'jpeg-q10'
    point.mkdir()
    good = dict(image='a.png', codec=point.name, width=200, height=200, compressed_bytes=1000,
                size_definition='actual_jpeg_file_bytes', bpp=0.2, psnr_db=29.0)
    other = {**good, 'image': 'b.png'}
    changes = {'duplicate': {'image': 'a.png'}, 'dimension': {'width': 100}, 'count': {'compressed_bytes': 0},
               'bpp': {'bpp': 0.1}, 'size': {'size_definition': 'entropy_strings'},
               'nonfinite': {'psnr_db': float('inf')}}
    rows = [good] if problem == 'missing' else [good, {**other, **changes[problem]}]
    pd.DataFrame(rows).to_csv(point / 'per_image_results.csv', index=False)
    pd.DataFrame([{'avg_bpp': 0.2, 'avg_psnr_db': 29.0}]).to_csv(point / 'summary.csv', index=False)
    with pytest.raises(ValueError, match=match):
        read_rd_point(tmp_path, point.name, {'a.png': (200, 200), 'b.png': (200, 200)}, jpeg=True)


@pytest.mark.parametrize("wrong_digest", [False, True])
def test_frozen_kodak_report_uses_same_points_without_reselecting(tmp_path, capsys, wrong_digest):
    from evaluation.rd_results import KODAK_NAMES, RD_METRICS, file_sha256, image_inputs
    from scripts import report_rd

    kodak = tmp_path / 'kodak'
    kodak.mkdir()
    for name in KODAK_NAMES:
        Image.new('RGB', (200, 200)).save(kodak / name)
    images, _ = image_inputs(kodak)
    directory = tmp_path / 'kodak-results'
    qualities = [10, 20, 30, 50]
    lambdas = [0.0035, 0.0067, 0.013, 0.025]
    checkpoints = []

    def write_rows(experiment, index, learned):
        output = directory / experiment
        output.mkdir(parents=True)
        byte_count = (800 if learned else 1000) * (index + 1)
        definition = 'sh01_complete_bitstream_including_header' if learned else 'actual_jpeg_file_bytes'
        pd.DataFrame([{'image': image['name'], 'codec': experiment, 'width': 200, 'height': 200,
                       'compressed_bytes': byte_count, 'size_definition': definition,
                       'bpp': 8 * byte_count / 40000, 'psnr_db': 27 + index} for image in images]).to_csv(
            output / 'per_image_results.csv', index=False,
        )

    for index, (quality, lmbda) in enumerate(zip(qualities, lambdas)):
        snapshot = tmp_path / f'point-{index}.pt'
        snapshot.write_bytes(bytes([index]))
        checkpoints.append({'name': snapshot.stem, 'path': str(snapshot), 'sha256': file_sha256(snapshot),
                            'lmbda': lmbda, 'best_epoch': 120})
        write_rows(snapshot.stem, index, learned=True)
        write_rows(f'jpeg-q{quality}', index, learned=False)
    validation_path = tmp_path / 'bd_rate.json'
    validation_path.write_text(json.dumps({
        'dataset': 'div2k-validation', 'status': 'complete', 'metrics': RD_METRICS, 'beats_jpeg': True,
        'best_candidate': 'trial-000000', 'comparison': {'candidates': {'trial-000000': {'bd_rate_percent': -20}}},
        'jpeg_qualities': qualities, 'curve_lambdas': {'trial-000000': lambdas}, 'kodak_handoff': {
            'candidate': 'trial-000000', 'widths': {'num_channels': 64, 'latent_channels': 96},
            'curve_epochs': 150, 'checkpoints': checkpoints,
        },
    }), encoding='utf-8')
    original = validation_path.read_bytes()
    manifest = {'images': images, 'jpeg_qualities': qualities,
                'checkpoints': [{'name': point['name'], 'sha256': point['sha256']} for point in checkpoints]}
    if wrong_digest:
        manifest['checkpoints'][0]['sha256'] = 'incorrect'
    (directory / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')

    args = ['--div2k-report', str(validation_path), '--image-dir', str(kodak)]
    assert report_rd.main(args) == 0
    command = capsys.readouterr().out
    assert 'scripts.evaluate' in command and command.count('--checkpoint') == len(lambdas)
    assert not (tmp_path / 'kodak-bd-rate.json').exists()
    assert report_rd.main([*args, '--evaluation-dir', str(directory)]) == (2 if wrong_digest else 0)
    report = json.loads((tmp_path / 'kodak-bd-rate.json').read_text(encoding='utf-8'))
    assert validation_path.read_bytes() == original
    if wrong_digest:
        assert report['status'] == 'inconclusive' and 'comparison' not in report
    else:
        assert report['candidate'] == 'trial-000000' and report['beats_jpeg']
        assert report['comparison']['candidates']['trial-000000']['bd_rate_percent'] == pytest.approx(-20)


if __name__ == '__main__': unittest.main()
