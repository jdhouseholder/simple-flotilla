import numpy as np
import pytest

from simple_flotilla import serde


@pytest.mark.parametrize("size", [4, 8])
def test_network_order(size):
    encode = getattr(serde, f"uint{8 * size}_ndarray_to_bytes")
    decode = getattr(serde, f"uint{8 * size}_ndarray_from_bytes")
    values = np.array([0, 1, 2 ** (8 * size) - 1, 0x80FF], dtype=f"u{size}")
    raw = b"".join(int(v).to_bytes(size, "big") for v in values)
    assert encode(values.reshape(2, 2)) == raw
    np.testing.assert_array_equal(decode(raw), values, strict=True)
    with pytest.raises(ValueError):
        decode(raw[:-1])
    with pytest.raises(ValueError):
        encode(values.astype(float))
