"""Run a strictly verified historical v1 command in an isolated subprocess."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('module', choices=('src.ar_guided.listen', 'src.ar_guided.train'))
    args, rest = p.parse_known_args()
    root = Path(__file__).resolve().parents[1]/'docs/ar-redesign/frozen_guided_v1'
    for name, digest in json.loads((root/'manifest.json').read_text()).items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Historical source snapshot changed')
    code = 'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module(sys.argv.pop(1),run_name="__main__")'
    subprocess.run([sys.executable, '-c', code, str(root), args.module, *rest], check=True)


if __name__ == '__main__':
    main()
