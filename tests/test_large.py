"""Opt-in end-to-end checks. Each query selects a whole column."""

import asyncio
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from simple_pirate import simplepir, supa_fast
from simple_pirate.parameters import solve_system_parameters

from simple_flotilla.flotilla import FlotillaClient


async def check_columns(cfg, path, first, stride):
    async with FlotillaClient(cfg) as fleet:
        p = fleet.parameters
        data = np.memmap(path, mode="r", dtype="<u8").reshape(p.entries, -1)
        info = await fleet.get_offline_info()
        client = simplepir.SimplePirClient(
            p, simplepir.OfflineData(info["key"], info["hint"])
        )
        if first == 0:
            db = simplepir.process_database(p, data.ravel())
            db -= p.plaintext_modulus // 2
            np.testing.assert_array_equal(
                info["hint"], supa_fast.matmul_u32_tiled(db, client.A), strict=True
            )
            del db

        packed = max(1, p.db_entries_per_zp_element)
        checked = 0
        for col in range(first, p.db_cols, stride):
            state, query = client.query(col * packed)
            answer = await fleet.answer(query)
            # The row and field within a packed element only affect recovery.
            for start in range(col * packed, p.entries, p.db_cols * packed):
                for i in range(start, min(start + packed, p.entries)):
                    local = replace(state, index=i, effective_index=i // packed)
                    result = client.recover_large_record(local, answer)
                    assert np.array_equal(result, data[i]), (col, i)
                    checked += 1
        return checked


def check_client(args):
    return asyncio.run(check_columns(*args))


@pytest.mark.slow
@pytest.mark.parametrize("bits", [1, 8, 32, 64, 3520, 512])
def test_all_records_at_scale(start_fleet, bits):
    entries = 30_000 if bits == 3520 else 1_000_000
    third = solve_system_parameters(entries, bits).db_cols // 3
    ranges = [(0, third), (third, 2 * third), (2 * third, -1)]
    cfg, data, _ = start_fleet(entries, bits, ranges)
    # Spawn independent clients. Forking an active gRPC server is unsafe.
    count = min(8, os.cpu_count() or 1)
    jobs = [(cfg, data.filename, i, count) for i in range(count)]
    with ProcessPoolExecutor(
        max_workers=count, mp_context=multiprocessing.get_context("spawn")
    ) as clients:
        assert sum(clients.map(check_client, jobs)) == entries
