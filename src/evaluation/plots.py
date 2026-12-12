from pathlib import Path
import os
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg', force=True)
import matplotlib.pyplot as plt
import pandas as pd

def summarize_and_plot(directory):
    directory = Path(directory)
    frames = []
    inputs = sorted(p for p in directory.glob('*/per_image_results.csv')
                    if p.parent.name != 'visualization_v3')
    for p in inputs:
        frame = pd.read_csv(p)
        frame['experiment'] = p.parent.name
        frames.append(frame)
    if not frames:
        raise ValueError(f'No individual CSV files in {directory}')
    results = pd.concat(frames,ignore_index=True)
    image_sets = [set(f.image) for f in frames]
    if any(f.image.duplicated().any() for f in frames) or any(s != image_sets[0] for s in image_sets):
        raise ValueError('Incomplete or inconsistent experiments; resume evaluation first')
    if (directory/'manifest.json').exists():
        import json
        manifest = json.loads((directory/'manifest.json').read_text())
        expected = {x['name'] for x in manifest['images']}
        if image_sets[0] != expected:
            raise ValueError('Incomplete image coverage')
        if 'checkpoints' in manifest and 'jpeg_qualities' in manifest:
            expected_runs = {x['name'] for x in manifest['checkpoints']} | {f'jpeg-q{q}' for q in manifest['jpeg_qualities']} | {f'compressai-q{q}' for q in manifest.get('compressai_qualities', [])}
            if set(results.experiment) != expected_runs:
                raise ValueError('Incomplete experiment coverage')
    cols = ['bpp','psnr_db','ms_ssim','encode_time_ms','decode_time_ms','compressed_bytes']
    summary = results.groupby(['experiment','codec','size_definition'],as_index=False,dropna=False)[cols].mean().rename(columns={c:'avg_'+c for c in cols})
    # Keep the original CSV files untouched, including on legacy runs.
    dest = directory/'visualization_v3'
    dest.mkdir(exist_ok=True)
    results.to_csv(dest/'per_image_results.csv',index=False)
    summary.to_csv(dest/'summary.csv',index=False)
    import hashlib, json
    (dest/'visualization_manifest.json').write_text(json.dumps({'plot_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'input_sha256': {str(p.relative_to(directory)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}},indent=2))
    summary = summary.rename(columns={'avg_'+c:c for c in cols})
    for metric,label in [('psnr_db','PSNR (dB)'),('ms_ssim','MS-SSIM')]:
        fig,ax = plt.subplots(figsize=(9,5))
        jpeg = summary[summary.experiment.str.startswith('jpeg-')].sort_values('bpp')
        ca = summary[summary.experiment.str.startswith('compressai-')].sort_values('bpp')
        learned = summary[~summary.experiment.str.startswith(('jpeg-','compressai-'))].sort_values('bpp')
        for group, name, marker in [(learned,'Scale Hyperprior','o'),(jpeg,'JPEG','s'),(ca,'CompressAI','^')]:
            if not group.empty:
                ax.plot(group.bpp,group[metric],marker=marker,label=name)
                for row in group.itertuples():
                    short = row.experiment
                    ax.annotate(short,(row.bpp,getattr(row,metric)),xytext=(4,5),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Bits per pixel',ylabel=label,title=label+' vs BPP')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(dest/f'{metric}_vs_bpp.png',dpi=200); plt.close(fig)
    print(summary.to_string(index=False))
    return dest

if __name__ == '__main__':
    import sys
    summarize_and_plot(sys.argv[1])
