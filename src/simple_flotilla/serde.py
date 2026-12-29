import numpy as np


def uint64_ndarray_to_bytes(arr: np.ndarray) -> bytes:
    if not isinstance(arr, np.ndarray) or arr.dtype != np.uint64:
        raise ValueError("Expected a uint64 array")
    return arr.astype(">u8", copy=False).tobytes()


def uint64_ndarray_from_bytes(b: bytes) -> np.ndarray:
    dtype_big_endian = np.dtype(">u8")
    arr = np.frombuffer(b, dtype=dtype_big_endian)
    return arr.astype("=u8", copy=False)


def uint32_ndarray_to_bytes(arr: np.ndarray) -> bytes:
    if not isinstance(arr, np.ndarray) or arr.dtype != np.uint32:
        raise ValueError("Expected a uint32 array")
    return arr.astype(">u4", copy=False).tobytes()


def uint32_ndarray_from_bytes(b: bytes) -> np.ndarray:
    dtype_big_endian = np.dtype(">u4")
    arr = np.frombuffer(b, dtype=dtype_big_endian)
    return arr.astype("=u4", copy=False)


def validate_query(query: np.ndarray, parameters) -> None:
    """Check the public shape and padding produced by SimplePirClient.query."""
    shape = (parameters.compression_columns * parameters.compression_squishing, 1)
    if (
        not isinstance(query, np.ndarray)
        or query.dtype != np.uint32
        or query.shape != shape
        or query[parameters.db_cols :].any()
    ):
        raise ValueError(f"Expected a zero-padded uint32 query of shape {shape}")
