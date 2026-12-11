"""Apply the glibc 2.41 sinpi/cospi declaration fix to this node's CUDA 12.8 SDK.

NVIDIA forum reference: https://forums.developer.nvidia.com/t/error-exception-specification-is-incompatible-for-cospi-sinpi-cospif-sinpif-with-glibc-2-41/323591
Only the node-local SDK is modified; each declaration must match exactly once.
"""
from pathlib import Path

HEADER = Path('/home/user/cuda-12.8-l4/include/crt/math_functions.h')


def main() -> None:
    text = HEADER.read_text()
    replacements = (
        ('double                 sinpi(double x);', 'double                 sinpi(double x) noexcept (true);'),
        ('float                  sinpif(float x);', 'float                  sinpif(float x) noexcept (true);'),
        ('double                 cospi(double x);', 'double                 cospi(double x) noexcept (true);'),
        ('float                  cospif(float x);', 'float                  cospif(float x) noexcept (true);'),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f'Expected exactly one unpatched declaration: {old}')
        text = text.replace(old, new, 1)
    HEADER.write_text(text)
    print('Patched four CUDA declarations for glibc 2.41')


if __name__ == '__main__':
    main()
