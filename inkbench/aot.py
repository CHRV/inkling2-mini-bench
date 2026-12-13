"""Triton compilation ahead of time: prepare() (CPU container, no GPU) compiles for the target; build() (GPU)
repeats the same call, which reads the binary from TRITON_CACHE_DIR instead of recompiling. ptxas runs on the
host: no GPU required."""

from __future__ import annotations

import os

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def target(arch: int | None = None) -> GPUTarget:
    """The target: the given arch (CPU, e.g. 120 for SM120), otherwise that of the current GPU."""
    if arch is None:
        return triton.runtime.driver.active.get_current_target()
    return GPUTarget("cuda", arch, 32)


def compile_kernel(fn, signature: dict, constexprs: dict, *, arch: int | None = None, num_warps: int = 4,
                   num_stages: int = 2, divisible: tuple = ()):
    """triton.compile of a @triton.jit, signature {name: '*bf16' | 'i32' | 'constexpr', ...}. divisible: arguments that
    the launcher guarantees to be multiples of 16 (pointers aligned on 16 bytes, integers), the tt.divisibility hint
    that the JIT sets by itself; without it the loads are neither vectorized nor pipelined (cp.async)."""
    names = list(fn.arg_names)
    attrs = {(names.index(n),): [["tt.divisibility", 16]] for n in divisible}
    try:
        src = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    except TypeError:  # Triton before 3.3: 'constants'
        src = ASTSource(fn=fn, signature=signature, constants=constexprs, attrs=attrs)
    return triton.compile(src, target=target(arch), options={"num_warps": num_warps, "num_stages": num_stages})


def cache_files() -> int:
    root = os.environ.get("TRITON_CACHE_DIR", os.path.expanduser("~/.triton/cache"))
    return sum(len(f) for _, _, f in os.walk(root)) if os.path.isdir(root) else 0
