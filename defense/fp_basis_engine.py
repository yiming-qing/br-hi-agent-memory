"""Python bindings for the production C++17 Dual-Prime F_p Linear Basis Engine.

Supports:
  - `mode="p61"`  : Mersenne prime p = 2^61 - 1 (64-bit zero-division, ultra-low latency)
  - `mode="p127"` : Mersenne prime p = 2^127 - 1 (128-bit zero-division, cryptographic collision bound)

Zero hidden O(M+T) dictionary: arbitrary variable-length string/tuple source & key identifiers are
mapped directly into F_p via keyed BLAKE2b universal hashing H_kappa: {0,1}* -> F_p.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Hashable, Literal, Sequence, Tuple

MERSENNE_61 = (1 << 61) - 1
MERSENNE_127 = (1 << 127) - 1
FieldMode = Literal["p61", "p127"]

_DIR = Path(__file__).resolve().parent
_SYS = platform.system()
_EXT = ".dll" if _SYS == "Windows" else (".dylib" if _SYS == "Darwin" else ".so")
_DLL_PATH = _DIR / f"fp_basis_engine{_EXT}"
_CPP_PATH = _DIR / "fp_basis_engine.cpp"
_LIB: ctypes.CDLL | None = None


def _ensure_compiled() -> Path:
    if _DLL_PATH.exists():
        return _DLL_PATH
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx or not _CPP_PATH.exists():
        raise FileNotFoundError(
            f"Compiled engine not found at {_DLL_PATH} and no C++17 compiler found. "
            f"Compile manually with: g++ -O3 -std=c++17 -shared -fPIC -o {_DLL_PATH.name} fp_basis_engine.cpp"
        )
    cmd = [cxx, "-O3", "-std=c++17", "-shared"]
    if _SYS == "Windows":
        cmd.append("-static")
    else:
        cmd.append("-fPIC")
    cmd += ["-o", str(_DLL_PATH), str(_CPP_PATH)]
    subprocess.run(cmd, check=True, cwd=str(_DIR))
    return _DLL_PATH


def _load_lib() -> ctypes.CDLL:
    lib_path = _ensure_compiled()
    lib = ctypes.CDLL(str(lib_path))

    # p61 ABI
    lib.fp61_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.fp61_create.restype = ctypes.c_void_p
    lib.fp61_destroy.argtypes = [ctypes.c_void_p]
    lib.fp61_destroy.restype = None
    lib.fp61_reset.argtypes = [ctypes.c_void_p]
    lib.fp61_reset.restype = None
    lib.fp61_rank.argtypes = [ctypes.c_void_p]
    lib.fp61_rank.restype = ctypes.c_int
    lib.fp61_try_insert.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.fp61_try_insert.restype = ctypes.c_int
    lib.fp61_filter_stream.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fp61_filter_stream.restype = ctypes.c_int
    lib.fp61_filter_with_handle.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fp61_filter_with_handle.restype = ctypes.c_int

    # p127 ABI
    lib.fp127_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.fp127_create.restype = ctypes.c_void_p
    lib.fp127_destroy.argtypes = [ctypes.c_void_p]
    lib.fp127_destroy.restype = None
    lib.fp127_reset.argtypes = [ctypes.c_void_p]
    lib.fp127_reset.restype = None
    lib.fp127_rank.argtypes = [ctypes.c_void_p]
    lib.fp127_rank.restype = ctypes.c_int
    lib.fp127_try_insert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.fp127_try_insert.restype = ctypes.c_int
    lib.fp127_filter_stream.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fp127_filter_stream.restype = ctypes.c_int
    lib.fp127_filter_with_handle.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.fp127_filter_with_handle.restype = ctypes.c_int

    lib.fp127_mul_test.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.fp127_mul_test.restype = None
    lib.fp127_inv_test.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.fp127_inv_test.restype = None

    # Same-language C++17 B5 baselines (Round 2 apples-to-apples)
    lib.b5_naive_enum_compact.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.b5_naive_enum_compact.restype = ctypes.c_int

    lib.b5_visible_branch_compact.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.b5_visible_branch_compact.restype = ctypes.c_int

    lib.b5_dfs_nomemo_compact.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.b5_dfs_nomemo_compact.restype = ctypes.c_int
    return lib


def get_engine_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def hash_to_fp61(val: Hashable, salt: bytes) -> int:
    """Stateless keyed BLAKE2b hash into F_{2^61-1} (zero dictionary)."""
    if isinstance(val, int) and not isinstance(val, bool) and 0 <= val < MERSENNE_61:
        return val
    raw = f"{type(val).__qualname__}:{val!r}".encode("utf-8")
    digest = hashlib.blake2b(raw, key=salt, digest_size=16).digest()
    lo, hi = struct.unpack("<QQ", digest)
    return ((hi << 64) | lo) % MERSENNE_61


def hash_to_fp127_pair(val: Hashable, salt: bytes) -> Tuple[int, int]:
    """Stateless keyed BLAKE2b hash into F_{2^127-1}, returned as (lo64, hi64)."""
    if isinstance(val, int) and not isinstance(val, bool) and 0 <= val < MERSENNE_127:
        v = val
    else:
        raw = f"{type(val).__qualname__}:{val!r}".encode("utf-8")
        digest = hashlib.blake2b(raw, key=salt, digest_size=32).digest()
        w0, w1, w2, w3 = struct.unpack("<QQQQ", digest)
        v = ((w3 << 192) | (w2 << 128) | (w1 << 64) | w0) % MERSENNE_127
    return (v & 0xFFFFFFFFFFFFFFFF, v >> 64)


class NativeFpBasis:
    """Reusable native C++17 F_p incremental row-echelon linear basis (supports p61 and p127)."""

    def __init__(
        self,
        k: int,
        b: int,
        mode: FieldMode = "p61",
        salt_src: bytes = b"esorics27-src-k1",
        salt_key: bytes = b"esorics27-key-k1",
    ) -> None:
        if k <= 0 or b < 0:
            raise ValueError(f"Invalid (k={k}, b={b})")
        self.k = k
        self.b = b
        self.dim = k * (b + 1)
        self.mode: FieldMode = mode
        self.salt_src = salt_src
        self.salt_key = salt_key
        self._lib = get_engine_lib()
        self._handle = (
            self._lib.fp61_create(k, b) if mode == "p61" else self._lib.fp127_create(k, b)
        )
        if not self._handle:
            raise MemoryError(f"Failed to allocate native F_p basis (mode={mode}, k={k}, b={b})")

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        if h:
            if self.mode == "p61":
                self._lib.fp61_destroy(h)
            else:
                self._lib.fp127_destroy(h)
            self._handle = None

    def reset(self) -> None:
        if self.mode == "p61":
            self._lib.fp61_reset(self._handle)
        else:
            self._lib.fp127_reset(self._handle)

    @property
    def rank(self) -> int:
        if self.mode == "p61":
            return int(self._lib.fp61_rank(self._handle))
        return int(self._lib.fp127_rank(self._handle))

    def try_insert_raw(self, source: Hashable, key: Hashable) -> bool:
        if self.mode == "p61":
            s_fp = hash_to_fp61(source, self.salt_src)
            t_fp = hash_to_fp61(key, self.salt_key)
            return bool(self._lib.fp61_try_insert(self._handle, s_fp, t_fp))
        s_lo, s_hi = hash_to_fp127_pair(source, self.salt_src)
        t_lo, t_hi = hash_to_fp127_pair(key, self.salt_key)
        return bool(self._lib.fp127_try_insert(self._handle, s_lo, s_hi, t_lo, t_hi))

    def filter_indices(self, sources: Sequence[Hashable], keys: Sequence[Hashable]) -> list[int]:
        """Reset handle and return indices of linearly independent basis rows (<= k*(b+1))."""
        n = len(sources)
        if n == 0:
            return []
        out_idx = (ctypes.c_int32 * self.dim)()
        if self.mode == "p61":
            s_arr = (ctypes.c_uint64 * n)(*(hash_to_fp61(s, self.salt_src) for s in sources))
            k_arr = (ctypes.c_uint64 * n)(*(hash_to_fp61(t, self.salt_key) for t in keys))
            kept = self._lib.fp61_filter_with_handle(self._handle, n, s_arr, k_arr, out_idx)
        else:
            s_pairs = [hash_to_fp127_pair(s, self.salt_src) for s in sources]
            k_pairs = [hash_to_fp127_pair(t, self.salt_key) for t in keys]
            s_lo = (ctypes.c_uint64 * n)(*(p[0] for p in s_pairs))
            s_hi = (ctypes.c_uint64 * n)(*(p[1] for p in s_pairs))
            t_lo = (ctypes.c_uint64 * n)(*(p[0] for p in k_pairs))
            t_hi = (ctypes.c_uint64 * n)(*(p[1] for p in k_pairs))
            kept = self._lib.fp127_filter_with_handle(
                self._handle, n, s_lo, s_hi, t_lo, t_hi, out_idx
            )
        return [int(out_idx[i]) for i in range(kept)]

    def filter_prehashed_p61(
        self, s_fp_seq: Sequence[int], t_fp_seq: Sequence[int]
    ) -> list[int]:
        """Zero-hashing fast path for prehashed p61 coordinates."""
        n = len(s_fp_seq)
        if n == 0:
            return []
        out_idx = (ctypes.c_int32 * self.dim)()
        s_arr = (ctypes.c_uint64 * n)(*s_fp_seq)
        k_arr = (ctypes.c_uint64 * n)(*t_fp_seq)
        kept = self._lib.fp61_filter_with_handle(self._handle, n, s_arr, k_arr, out_idx)
        return [int(out_idx[i]) for i in range(kept)]

    def filter_prehashed_p127(
        self, s_pairs: Sequence[Tuple[int, int]], t_pairs: Sequence[Tuple[int, int]]
    ) -> list[int]:
        """Zero-hashing fast path for prehashed p127 (lo64, hi64) coordinates."""
        n = len(s_pairs)
        if n == 0:
            return []
        out_idx = (ctypes.c_int32 * self.dim)()
        s_lo = (ctypes.c_uint64 * n)(*(p[0] for p in s_pairs))
        s_hi = (ctypes.c_uint64 * n)(*(p[1] for p in s_pairs))
        t_lo = (ctypes.c_uint64 * n)(*(p[0] for p in t_pairs))
        t_hi = (ctypes.c_uint64 * n)(*(p[1] for p in t_pairs))
        kept = self._lib.fp127_filter_with_handle(
            self._handle, n, s_lo, s_hi, t_lo, t_hi, out_idx
        )
        return [int(out_idx[i]) for i in range(kept)]


def b5_naive_enum_filter_int(
    sources: Sequence[int],
    keys: Sequence[int],
    k: int,
    b: int,
    timeout_ms: float = 0.0,
) -> Tuple[list[int], int, bool]:
    """Same-language C++17 naive subset-enumeration B5 on compact int32 IDs."""
    n = len(sources)
    if n == 0:
        return [], 0, False
    lib = get_engine_lib()
    s_arr = (ctypes.c_int32 * n)(*sources)
    t_arr = (ctypes.c_int32 * n)(*keys)
    out_idx = (ctypes.c_int32 * n)()
    nodes = ctypes.c_uint64(0)
    timed_out = ctypes.c_int32(0)
    kept = lib.b5_naive_enum_compact(
        n, s_arr, t_arr, k, b, float(timeout_ms), out_idx, ctypes.byref(nodes), ctypes.byref(timed_out)
    )
    return [int(out_idx[i]) for i in range(kept)], int(nodes.value), bool(timed_out.value)


def b5_visible_branch_filter_int(
    sources: Sequence[int],
    keys: Sequence[int],
    k: int,
    b: int,
    timeout_ms: float = 0.0,
) -> Tuple[list[int], int, int, bool]:
    """Same-language C++17 O(k^b) visible-source-branching + memoization B5 on int32 IDs."""
    n = len(sources)
    if n == 0:
        return [], 0, 0, False
    lib = get_engine_lib()
    s_arr = (ctypes.c_int32 * n)(*sources)
    t_arr = (ctypes.c_int32 * n)(*keys)
    out_idx = (ctypes.c_int32 * n)()
    nodes = ctypes.c_uint64(0)
    memo_entries = ctypes.c_uint64(0)
    timed_out = ctypes.c_int32(0)
    kept = lib.b5_visible_branch_compact(
        n,
        s_arr,
        t_arr,
        k,
        b,
        float(timeout_ms),
        out_idx,
        ctypes.byref(nodes),
        ctypes.byref(memo_entries),
        ctypes.byref(timed_out),
    )
    return (
        [int(out_idx[i]) for i in range(kept)],
        int(nodes.value),
        int(memo_entries.value),
        bool(timed_out.value),
    )


def b5_dfs_nomemo_filter_int(
    sources: Sequence[int],
    keys: Sequence[int],
    k: int,
    b: int,
    timeout_ms: float = 0.0,
) -> Tuple[list[int], int, bool]:
    """Same-language C++17 zero-memo O(n+k+b)-workspace binary-decision DFS B5 on int32 IDs."""
    n = len(sources)
    if n == 0:
        return [], 0, False
    lib = get_engine_lib()
    s_arr = (ctypes.c_int32 * n)(*sources)
    t_arr = (ctypes.c_int32 * n)(*keys)
    out_idx = (ctypes.c_int32 * n)()
    nodes = ctypes.c_uint64(0)
    timed_out = ctypes.c_int32(0)
    kept = lib.b5_dfs_nomemo_compact(
        n,
        s_arr,
        t_arr,
        k,
        b,
        float(timeout_ms),
        out_idx,
        ctypes.byref(nodes),
        ctypes.byref(timed_out),
    )
    return [int(out_idx[i]) for i in range(kept)], int(nodes.value), bool(timed_out.value)
