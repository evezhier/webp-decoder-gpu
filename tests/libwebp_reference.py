from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def load_libwebp_reference():
    """JIT-compile the benchmark-only direct libwebp extension once."""
    source = Path(__file__).with_name("_libwebp_reference.cpp")
    return load(
        name="_vp8_libwebp_reference",
        sources=[str(source)],
        extra_cflags=["-O3", "-std=c++17"],
        extra_ldflags=["-lwebp"],
        verbose=False,
    )
