import itertools
import os
from contextlib import ExitStack

import numpy as np
import pytest

# Each loopback worker uses its own Numba pool.
os.environ.setdefault("NUMBA_NUM_THREADS", "2")


@pytest.fixture
def start_fleet(tmp_path):
    """Serve real gRPC workers on ephemeral ports with a shared read-only file."""
    from simple_pirate.parameters import solve_system_parameters

    from simple_flotilla.worker import Worker, create_server

    def start(entries=7, bits=8, ranges=None):
        params = solve_system_parameters(entries, bits)
        if ranges is None:
            cols = params.db_cols
            cuts = sorted({0, 1, max(1, cols - 2), cols})
            ranges = list(itertools.pairwise(cuts))
        data = np.random.default_rng(42).integers(
            0,
            1 << min(bits, 64),
            (entries, params.db_entries_per_logical_entry),
            dtype=np.uint64,
        )
        data[0] = 0
        data[-1] = (1 << min(bits, 64)) - 1
        path = tmp_path / "data.bin"
        data.astype("<u8").tofile(path)
        base = {"key": "demo seed", "entries": entries, "bits_per_entry": bits}
        refs, workers = [], []
        for i, (start, stop) in enumerate(ranges):
            bounds = {"shard_start": start, "shard_stop": stop}
            worker = Worker(dict(base, **bounds, data_path=path))
            server = create_server(worker)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            stack.callback(lambda s=server: s.stop(0).wait())
            refs.append(dict(bounds, node_id=i, address=f"127.0.0.1:{port}"))
            workers.append(worker)

        return (
            dict(base, worker_refs=refs),
            np.memmap(path, dtype="<u8", mode="r", shape=data.shape),
            workers,
        )

    with ExitStack() as stack:
        yield start
