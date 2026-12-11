"""Run a bounded Inkling server launch with only one GPU layer."""
import asyncio
import os
import subprocess

import qualia


async def main():
    env = dict(os.environ, LD_LIBRARY_PATH='/tmp/llama-server-a100:/home/user/cuda-12.8-l4/lib')
    command = ['/tmp/llama-server-a100/llama-server', '-m', '/tmp/inkling-a100/Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf',
               '--host', '127.0.0.1', '--port', '8081', '--alias', 'inkling-2-mini', '--ctx-size', '128',
               '--parallel', '1', '--n-gpu-layers', '1', '--threads', '2', '--no-host', '--no-warmup', '--verbose']
    try:
        result = subprocess.run(command, env=env, timeout=70, check=False)
        gpu_layer_probe_exit_code = int(result.returncode)
    except subprocess.TimeoutExpired:
        gpu_layer_probe_exit_code = -124
    receipt = await qualia.add_evidence('gpu_layer_probe_exit_code', description='Exit status of bounded Inkling server launch with one A100 layer; -124 indicates timeout')
    print(f'One-layer GPU server exit={gpu_layer_probe_exit_code}; receipt={receipt}', flush=True)


if __name__ == '__main__':
    asyncio.run(main())
