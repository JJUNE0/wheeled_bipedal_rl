"""torch.compile's portable cache for --sacppmh_compile_cache NAME (a wall-clock lever; off by default).

torch >= 2.7 can export everything a process compiled ("Mega-Cache": inductor graphs, AOTAutograd entries, Triton
kernels and max-autotune's choices) with torch.compiler.save_cache_artifacts and import it into another process with
load_cache_artifacts. A run that loads a cache holding its graphs skips inductor's code generation and max-autotune's
benchmarking; Dynamo still traces. Local RTX 3090 check (a C1-sized MLP update, mode max-autotune-no-cudagraphs, fresh
cache dirs): first call 25.6 s -> 10.6 s, no autotuning, the same time per step. The kernels are those the compile mode
picks, so the cache changes compile time only.

The file is read before the first compile and written after training if it was not there (the first run to finish
writes it; the write is atomic). A bare NAME resolves inside $SACPP_COMPILE_CACHE_DIR (e.g. a local copy of the caches
shared by runs on the same GPU type). A cache that does not load is reported and
skipped: it never stops a run.
"""
from __future__ import annotations

import os

import torch

__all__ = ["resolve", "load", "save"]


def resolve(name: str) -> str:
    """'' -> '' (off); an absolute path as is; a bare name inside $SACPP_COMPILE_CACHE_DIR (the cwd if unset)."""
    if not name or os.path.isabs(name):
        return name
    return os.path.join(os.environ.get("SACPP_COMPILE_CACHE_DIR", ""), name)


def load(path: str) -> bool:
    """Import the cache at path into this process's inductor / Triton cache dirs; False if there is none or it fails."""
    if not path:
        return False
    if not os.path.isfile(path):
        print(f"[compile_cache] no cache at {path}: compiling from scratch, saving after training", flush=True)
        return False
    import torch._dynamo  # noqa: F401  (torch 2.7: importing torch.compiler._cache first hits an import cycle)
    try:
        with open(path, "rb") as f:
            info = torch.compiler.load_cache_artifacts(f.read())
    except Exception as e:   # a truncated or foreign file costs compile time, not the run
        print(f"[compile_cache] cannot load {path} ({type(e).__name__}: {e}); compiling from scratch", flush=True)
        return False
    if info is None:
        print(f"[compile_cache] {path} holds nothing", flush=True)
        return False
    print(f"[compile_cache] loaded {path} (torch {torch.__version__}): {len(info.inductor_artifacts)} inductor graphs, "
          f"{len(info.autotune_artifacts)} autotune entries", flush=True)
    return True


def save(path: str) -> None:
    """Write this process's compile artifacts to path unless a cache is there already. Runs after the run's summary and
    before its final checkpoint, so a failure here is reported and swallowed."""
    if not path or os.path.exists(path):
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        out = torch.compiler.save_cache_artifacts()
        if out is None:
            print(f"[compile_cache] nothing to save (torch {torch.__version__})", flush=True)
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(tmp, "wb") as f:
            f.write(out[0])
        os.replace(tmp, path)   # atomic: a run reading the directory never sees a partial file
    except Exception as e:
        print(f"[compile_cache] cannot save {path} (torch {torch.__version__}; {type(e).__name__}: {e})", flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        return
    print(f"[compile_cache] saved {path} (torch {torch.__version__}, {len(out[0]) / 2**20:.1f} MiB, "
          f"{len(out[1].inductor_artifacts)} inductor graphs, {len(out[1].autotune_artifacts)} autotune entries)",
          flush=True)
