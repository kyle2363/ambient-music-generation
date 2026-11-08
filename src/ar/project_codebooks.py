"""Create a fingerprinted read-only two-stream view of an existing DAC8 cache."""
import argparse
from pathlib import Path

from .data import CodeStore, atomic_json, fingerprint


def project(source, out):
    if Path(out).exists():
        raise ValueError('Projection output already exists')
    store = CodeStore(source)
    if store.n_codebooks != 8:
        raise ValueError('Projection requires a DAC8 source manifest')
    manifest = {**store.manifest, 'codec': {**store.manifest['codec'], 'n_codebooks': 2},
                'codebook_projection': {'source_n_codebooks': 8, 'source_fingerprint': store.fingerprint}}
    manifest['fingerprint'] = fingerprint({k: v for k, v in manifest.items()
        if k not in ('fingerprint', 'cache_bin', 'cache_index')})
    atomic_json(out, manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    print(project(args.source, args.out)['fingerprint'])
