"""Install the NVIDIA CUDA redistributable into node-local storage.

Requires NVIDIA's CUDA 12.8.1 JSON manifest at /home/user/cuda-redistrib-12.8.1.json.
Downloads official archives and verifies their SHA-256 before extraction.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tqdm import tqdm

MANIFEST = Path('/home/user/cuda-redistrib-12.8.1.json')
ARCHIVES = Path('/home/user/cuda-archives-l4')
DESTINATION = Path('/home/user/cuda-12.8-l4')
COMPONENTS = ('cuda_nvcc', 'cuda_cudart', 'cuda_cccl', 'libcublas')


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    ARCHIVES.mkdir(parents=True, exist_ok=True)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for component in (tuple(sys.argv[1:]) or COMPONENTS):
        metadata = manifest[component]['linux-x86_64']
        archive = ARCHIVES / Path(metadata['relative_path']).name
        url = 'https://developer.download.nvidia.com/compute/cuda/redist/' + metadata['relative_path']
        if not archive.exists():
            print(f'Downloading {component}', flush=True)
            subprocess.run(['curl', '-fL', '--progress-bar', url, '-o', str(archive)], check=True)
        digest = hashlib.sha256()
        with archive.open('rb') as handle, tqdm(total=archive.stat().st_size, unit='B', unit_scale=True, desc=f'Verify {component}') as progress:
            while block := handle.read(8 * 1024 * 1024):
                digest.update(block)
                progress.update(len(block))
        if digest.hexdigest() != metadata['sha256']:
            raise ValueError(f'SHA-256 mismatch for {archive}')
        print(f'Extracting verified {component}', flush=True)
        subprocess.run(['tar', '-xJf', str(archive), '-C', str(DESTINATION), '--strip-components=1'], check=True)
    print(f'CUDA ready at {DESTINATION}', flush=True)


if __name__ == '__main__':
    main()
