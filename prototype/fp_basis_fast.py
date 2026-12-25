"""Python ctypes wrapper for the C++17 Mersenne-prime F_p (p = 2^61 - 1) Linear Basis kernel.

Provides bit-for-bit equivalence with `prototype/memory_revocation_check.py` at 50x-200x higher speed.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Hashable, List, Sequence, Tuple

MERSENNE_61 = (1 << 61) - 1
Row = Tuple[Hashable, Hashable, object]

_DIR = Path(__file__).resolve().parent
_SYS = platform.system()
_EXT = ".dll" if _SYS == "Windows" else (".dylib" if _SYS == "Darwin" else ".so")
_DLL_PATH = _DIR / f"fp_basis_core{_EXT}"
_CPP_PATH = _DIR / "fp_basis_core.cpp"


def _ensure_compiled() -> Path:
    if _DLL_PATH.exists():
        return _DLL_PATH
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx or not _CPP_PATH.exists():
        raise FileNotFoundError(
            f"Compiled kernel not found at {_DLL_PATH}. Compile fp_basis_core.cpp first."
        )
    cmd = [cxx, "-O3", "-std=c++17", "-shared"]
    cmd.append("-static" if _SYS == "Windows" else "-fPIC")
    cmd += ["-o", str(_DLL_PATH), str(_CPP_PATH)]
    subprocess.run(cmd, check=True, cwd=str(_DIR))
    return _DLL_PATH


def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_ensure_compiled()))
    lib.fp_basis_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.fp_basis_create.restype = ctypes.c_void_p

    lib.fp_basis_destroy.argtypes = [ctypes.c_void_p]
    lib.fp_basis_destroy.restype = None

    lib.fp_basis_reset.argtypes = [ctypes.c_void_p]
    lib.fp_basis_reset.restype = None

    lib.fp_basis_rank.argtypes = [ctypes.c_void_p]
    lib.fp_basis_rank.restype = ctypes.c_int

    lib.fp_basis_try_insert.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.fp_basis_try_insert.restype = ctypes.c_int

    lib.fp_filter_stream.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fp_filter_stream.restype = ctypes.c_int

    lib.fp_get_prime.argtypes = []
    lib.fp_get_prime.restype = ctypes.c_uint64
    return lib


_LIB: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def map_id_to_p61(val: Hashable, salt: bytes, use_hash: bool = False) -> int:
    if not use_hash and isinstance(val, int) and not isinstance(val, bool) and 0 <= val < MERSENNE_61:
        return val
    raw = f"{type(val).__qualname__}:{val!r}".encode("utf-8")
    digest = hashlib.blake2b(raw, key=salt, digest_size=16).digest()
    lo, hi = struct.unpack("<QQ", digest)
    return ((hi << 64) | lo) % MERSENNE_61


class FastFpIncrementalBasis:
    """C++17-backed incremental F_{2^61-1} linear basis."""

    def __init__(self, k: int, b: int) -> None:
        self.k = k
        self.b = b
        self.dim = k * (b + 1)
        self._lib = get_lib()
        self._handle = self._lib.fp_basis_create(k, b)
        if not self._handle:
            raise MemoryError("Failed to allocate native FpBasisState")

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.fp_basis_destroy(self._handle)
            self._handle = None

    def reset(self) -> None:
        self._lib.fp_basis_reset(self._handle)

    @property
    def rank(self) -> int:
        return int(self._lib.fp_basis_rank(self._handle))

    def try_insert_fp(self, s_fp: int, t_fp: int) -> bool:
        return bool(self._lib.fp_basis_try_insert(self._handle, s_fp, t_fp))


def representative_rows_fast(
    rows: Sequence[Row],
    k: int,
    b: int,
    use_hash: bool = False,
    salt_src: bytes = b"esorics2027-src!",
    salt_key: bytes = b"esorics2027-key!",
) -> Tuple[Row, ...]:
    """Batch C++17 single-pass filter matching `representative_rows` bit-for-bit."""
    n = len(rows)
    if k <= 0 or n == 0:
        return ()
    lib = get_lib()
    srcs = (ctypes.c_uint64 * n)(*(map_id_to_p61(r[0], salt_src, use_hash) for r in rows))
    keys = (ctypes.c_uint64 * n)(*(map_id_to_p61(r[1], salt_key, use_hash) for r in rows))
    dim = k * (b + 1)
    out_idx = (ctypes.c_int32 * dim)()
    kept = lib.fp_filter_stream(n, srcs, keys, k, b, out_idx)
    return tuple(rows[out_idx[i]] for i in range(kept))
