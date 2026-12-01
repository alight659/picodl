# dtype control. Default float64.

#     import picodl
#     picodl.set_default_dtype("float32")        # global default for new tensors/layers
#     with picodl.default_dtype("float16"): ...  # scoped default
#     Linear(4, 4, dtype="float32")              # per layer
#     net.astype("float32")                      # convert a whole net in place
#     Tensor(x, dtype="float32")                 # per tensor
from contextlib import contextmanager
import numpy as np

_ALIASES = {
    "half": "float16", "fp16": "float16",
    "single": "float32", "fp32": "float32",
    "double": "float64", "fp64": "float64", "float": "float64",
    "fp128": "longdouble", "float128": "longdouble",
}
_default = np.dtype(np.float64)


def resolve_dtype(dtype):
    # str / np.dtype / type -> np.dtype. Only floating dtypes allowed (float16, float32, float64, longdouble, and bfloat16 if ml_dtypes is installed)
    if dtype is None:
        return _default
    if isinstance(dtype, str):
        name = dtype.lower().replace("np.", "").replace("numpy.", "")
        dtype = _ALIASES.get(name, name)
        if dtype == "bfloat16":
            try:
                import ml_dtypes  # for bfloat16 dtype
            except ImportError:
                raise ValueError("bfloat16 needs: pip install ml_dtypes")
    try:
        dt = np.dtype(dtype)
    except TypeError:
        raise ValueError(f"unknown dtype: {dtype!r}")
    if not (np.issubdtype(dt, np.floating) or dt.name == "bfloat16"):
        raise ValueError(f"picodl needs a floating dtype, got {dt}")
    return dt


def set_default_dtype(dtype):
    global _default
    _default = resolve_dtype(dtype)


def get_default_dtype():
    return _default


@contextmanager
def default_dtype(dtype):
    global _default
    old = _default
    _default = resolve_dtype(dtype)
    try:
        yield
    finally:
        _default = old
