"""Compiles kernels/*.cu on first use (CuPy caches the binaries on disk)."""
import functools
import pathlib

import cupy as cp

_DIR = pathlib.Path(__file__).with_name('kernels')


@functools.lru_cache(None)
def module(file, *defines):
    code = (_DIR / 'common.cuh').read_text() + (_DIR / file).read_text()
    return cp.RawModule(code=code, options=('-std=c++14',) + tuple('-D' + d for d in defines))


@functools.lru_cache(None)
def kernel(file, name, *defines):
    return module(file, *defines).get_function(name)


def blocks(n, size):
    return -(-n // size)
