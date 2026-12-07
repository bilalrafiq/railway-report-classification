"""Verify published payload hashes, optionally rerun the frozen held-out numerical audit."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recompute-heldout', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'PUBLICATION_MANIFEST.json').read_text())
    for name, expected in manifest['files'].items():
        p = ROOT / name
        if not p.is_file() or p.is_symlink():
            raise ValueError('Missing or symlinked payload: ' + name)
        with p.open('rb') as f:
            actual = hashlib.sha256(f.read()).hexdigest()
        if actual != expected['sha256'] or p.stat().st_size != expected['size_bytes']:
            raise ValueError('Changed payload: ' + name)
    print('PASS: {} publication payload hashes'.format(len(manifest['files'])), flush=True)
    if args.recompute_heldout:
        with tempfile.TemporaryDirectory(prefix='railway_heldout_verify_') as tmp:
            base = Path(tmp)
            new = base / 'independent_test_results_review_20261207'
            old = base / 'independent_results_review_20261207'
            new.mkdir(); old.mkdir()
            shutil.copytree(ROOT / 'independent_test/study', new / 'study')
            shutil.copytree(ROOT / 'independent_training/study', old / 'study')
            shutil.copyfile(ROOT / 'verification/independent_test/metrics_audit.py', new / 'metrics_audit.py')
            subprocess.run([sys.executable, '-B', str(new / 'metrics_audit.py')], check=True,
                           stdout=subprocess.DEVNULL)
            actual = json.loads((new / 'metrics_verified.json').read_text())
            expected = json.loads((ROOT / 'verification/independent_test/metrics_verified.json').read_text())
            if actual != expected:
                raise ValueError('Numerical audit differs from the published verified result')
        print('PASS: held-out predictions, replay identity and all 20,000 frozen bootstrap draws')

if __name__ == '__main__':
    main()
