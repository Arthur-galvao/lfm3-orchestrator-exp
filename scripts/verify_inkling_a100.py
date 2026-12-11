"""Verify the local GGUF against the pinned Hub revision."""
import asyncio
import hashlib
from pathlib import Path

import qualia
from huggingface_hub import HfApi
from tqdm import tqdm

MODEL = 'ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF'
REVISION = 'f0da1097633dd7c2f5733e4077cff861be122245'
NAME = 'Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf'
FILE = Path('/tmp/inkling-a100') / NAME


async def main():
    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    metadata = next(item for item in info.siblings if item.rfilename == NAME)
    hasher = hashlib.sha256()
    with FILE.open('rb') as handle, tqdm(total=metadata.size, desc='Verify Inkling GGUF', unit='B', unit_scale=True) as bar:
        while block := handle.read(8 * 1024 * 1024):
            hasher.update(block)
            bar.update(len(block))
    gguf_matches_pinned_sha256 = FILE.stat().st_size == metadata.size and hasher.hexdigest() == metadata.lfs.sha256
    receipt = await qualia.add_evidence('gguf_matches_pinned_sha256', description='Inkling Q2 GGUF matches the SHA-256 and size published for pinned Hub revision')
    print(f'GGUF integrity verified={gguf_matches_pinned_sha256}; receipt={receipt}', flush=True)
    if not gguf_matches_pinned_sha256:
        raise RuntimeError('Inkling GGUF hash mismatch')


if __name__ == '__main__':
    asyncio.run(main())
