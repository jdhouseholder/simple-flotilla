import asyncio
import threading
from pathlib import Path

import grpc
import numpy as np
import pytest
from simple_pirate import lib, simplepir

from simple_flotilla import flotilla_pb2, flotilla_pb2_grpc
from simple_flotilla.flotilla import FlotillaClient, WorkerClient, WorkerError
from simple_flotilla.load_cfg import load_cfg, load_database
from simple_flotilla.worker import Worker

CFG = Path(__file__).resolve().parents[1] / "cfg"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entries,bits,ranges",
    [
        (1, 1, [(0, -1)]),
        (101, 1, None),
        (35, 3, None),
        (7, 8, [(1, 4), (0, 1)]),
        (21, 8, [(0, 3), (3, 6)]),
        (21, 8, [(0, 2), (2, 4), (4, -1)]),
        (11, 9, None),
        (19, 10, None),
        (29, 32, None),
        (23, 64, None),
        (17, 128, None),
        (13, 512, None),
        (7, 3520, None),
    ],
)
async def test_shares_match_unsharded_products(start_fleet, entries, bits, ranges):
    cfg, data, _ = start_fleet(entries, bits, ranges)
    async with FlotillaClient(cfg) as fleet:
        params = fleet.parameters
        info = await fleet.get_offline_info()
        db = simplepir.process_database(params, data.ravel())
        matrix = lib.shake_rand_mat(
            info["key"], params.db_cols, params.lwe_secret_dimension
        )
        expected = (db - params.plaintext_modulus // 2) @ matrix
        np.testing.assert_array_equal(info["hint"], expected, strict=True)
        pir = simplepir.SimplePirClient(
            params, simplepir.OfflineData(info["key"], info["hint"])
        )
        for index in range(entries):
            state, query = pir.query(index)
            original = query.copy()
            answer = await fleet.answer(query)
            np.testing.assert_array_equal(query, original, strict=True)
            np.testing.assert_array_equal(
                answer, db @ query[: params.db_cols], strict=True
            )
            np.testing.assert_array_equal(
                pir.recover_large_record(state, answer), data[index], strict=True
            )


@pytest.mark.asyncio
async def test_direct_worker_expects_only_its_slice(start_fleet):
    cfg, data, workers = start_fleet(7, 8, [(0, 2), (2, 4)])
    params = workers[1].parameters
    client = WorkerClient(cfg["worker_refs"][1])
    db = simplepir.process_database(params, data.ravel())[:, 2:]
    try:
        part = np.array([[2**32 - 1], [2**31]], dtype=np.uint32)
        np.testing.assert_array_equal(await client.answer(part), db @ part, strict=True)
        hint = await client.hint(params.db_rows, params.lwe_secret_dimension)
        matrix = lib.shake_rand_rows(
            cfg["key"].encode(), 2, 4, params.lwe_secret_dimension
        )
        np.testing.assert_array_equal(
            hint, (db - params.plaintext_modulus // 2) @ matrix, strict=True
        )
        np.testing.assert_array_equal(await client.answer(part), db @ part, strict=True)
        with pytest.raises(ValueError, match="dimensions"):
            await client.hint(params.db_rows + 1, params.lwe_secret_dimension)
    finally:
        await client.close()
    assert client.channel is None


@pytest.mark.asyncio
async def test_concurrent_setup_and_answers(start_fleet, monkeypatch):
    cfg, data, workers = start_fleet()
    calls = 0
    original = workers[0].hint

    def count_hints():
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(workers[0], "hint", count_hints)
    async with FlotillaClient(cfg) as fleet:
        first, second = await asyncio.gather(
            fleet.get_offline_info(), fleet.get_offline_info()
        )
        assert calls == 1
        assert first is second
        pir = simplepir.SimplePirClient(
            fleet.parameters, simplepir.OfflineData(first["key"], first["hint"])
        )
        queries = [pir.query(i) for i in [6, 0, 2, 2]]
        answers = await asyncio.gather(*(fleet.answer(q) for _, q in queries))
        for (state, _), ans in zip(queries, answers, strict=True):
            assert pir.recover(state, ans) == data[state.index, 0]


@pytest.mark.parametrize(
    "ranges",
    [
        [],
        [(0, 3)],
        [(1, 4)],
        [(0, 1), (2, 4)],
        [(0, 3), (2, 4)],
        [(0, 4), (0, 4)],
        [(0, 0), (0, 4)],
        [(-1, 4)],
        [(0, 5)],
        [(0, -2)],
        [(0, 1.0), (1, 4)],
    ],
)
def test_reject_invalid_partition(ranges):
    refs = [
        {"address": f"localhost:{i}", "shard_start": s, "shard_stop": t}
        for i, (s, t) in enumerate(ranges)
    ]
    with pytest.raises(ValueError):
        FlotillaClient(
            {"entries": 7, "bits_per_entry": 8, "key": "test", "worker_refs": refs}
        )


@pytest.mark.parametrize("timeout", [False, 0, -1, float("inf"), float("nan"), "5"])
def test_deadline_is_positive_and_finite(timeout):
    with pytest.raises(ValueError, match="rpc_timeout"):
        WorkerClient({"address": "localhost:5000"}, timeout=timeout)


def test_reject_missing_or_duplicate_worker_address():
    cfg = load_cfg(CFG / "flotilla.toml")["flotilla"]
    cfg["worker_refs"][0]["address"] = cfg["worker_refs"][1]["address"]
    with pytest.raises(ValueError, match="distinct"):
        FlotillaClient(cfg)
    del cfg["worker_refs"][0]["address"]
    with pytest.raises(ValueError, match="address"):
        FlotillaClient(cfg)


@pytest.mark.asyncio
async def test_rpc_deadline(start_fleet, monkeypatch):
    cfg, _, workers = start_fleet(ranges=[(0, -1)])
    cfg["rpc_timeout"] = 0.1
    release = threading.Event()
    original = workers[0].hint

    def delayed():
        release.wait(5)
        return original()

    monkeypatch.setattr(workers[0], "hint", delayed)
    async with FlotillaClient(cfg) as fleet:
        try:
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await fleet.get_offline_info()
            assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            assert fleet.offline_info is None
        finally:
            release.set()


@pytest.mark.asyncio
async def test_failed_setup_cancels_peers_and_can_retry(start_fleet, monkeypatch):
    cfg, _, _ = start_fleet()
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def waiting():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def failing():
        await started.wait()
        raise WorkerError("unavailable")

    async with FlotillaClient(cfg) as fleet:
        with monkeypatch.context() as mp:
            mp.setattr(fleet.worker_clients[0], "hint_share", waiting)
            mp.setattr(fleet.worker_clients[1], "hint_share", failing)
            with pytest.raises(WorkerError, match="unavailable"):
                await asyncio.wait_for(fleet.get_offline_info(), timeout=5)
            assert stopped.is_set()
            assert fleet.offline_info is None and fleet.db_id_hash is None
        info = await fleet.get_offline_info()
        assert info["hint"].shape == (2, 1024)


@pytest.mark.asyncio
async def test_reject_malformed_query_before_dispatch(start_fleet):
    cfg, _, _ = start_fleet()
    async with FlotillaClient(cfg) as fleet:
        q = np.zeros((6, 1), dtype=np.uint32)
        bad_padding = q.copy()
        bad_padding[-1] = 1
        for bad in [
            q[:-1],
            q.ravel(),
            q.T,
            q.astype(np.uint64),
            q.astype(float),
            bad_padding,
        ]:
            with pytest.raises(ValueError, match="query"):
                await fleet.answer(bad)
        assert all(w.channel is None for w in fleet.worker_clients)


@pytest.mark.asyncio
async def test_grpc_rejects_wrong_number_of_words(start_fleet):
    cfg, _, _ = start_fleet()
    async with grpc.aio.insecure_channel(cfg["worker_refs"][0]["address"]) as channel:
        stub = flotilla_pb2_grpc.WorkerServiceStub(channel)
        for raw in [b"", b"abc", bytes(8)]:
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await stub.Answer(flotilla_pb2.AnswerRequest(query=raw), timeout=5)
            assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["swap", "key", "data", "hint"])
async def test_inconsistent_workers_never_cached(start_fleet, change, monkeypatch):
    cfg, _, workers = start_fleet(entries=21, ranges=[(0, 3), (3, 6)])
    if change == "swap":
        a, b = cfg["worker_refs"]
        a["address"], b["address"] = b["address"], a["address"]
    elif change == "key":
        cfg["key"] = "different"
    elif change == "data":
        workers[-1].db_id_hash = bytes(32)
    else:
        monkeypatch.setattr(workers[0], "hint", lambda: b"abc")
    async with FlotillaClient(cfg) as fleet:
        with pytest.raises(WorkerError):
            await fleet.get_offline_info()
        assert fleet.offline_info is None


@pytest.mark.asyncio
async def test_reject_stale_offline_data_and_truncated_answers(
    start_fleet, monkeypatch
):
    cfg, _, workers = start_fleet()
    query = np.zeros((6, 1), dtype=np.uint32)
    async with FlotillaClient(cfg) as fleet:
        await fleet.get_offline_info()
        with monkeypatch.context() as mp:
            mp.setattr(workers[0], "answer", lambda q: bytes(4))
            with pytest.raises(WorkerError, match="shape"):
                await fleet.answer(query)
        for worker in workers:
            worker.db_id_hash = bytes(32)
        with pytest.raises(WorkerError, match="database"):
            await fleet.answer(query)


def test_file_config_and_full_width_sentinel(tmp_path, monkeypatch):
    file = tmp_path / "test.toml"
    file.write_text(
        '[worker]\nentries=7\nbits_per_entry=8\nkey="test"\n'
        'shard_start=0\nshard_stop=-1\ndata_path="data.bin"\n'
    )
    db = np.arange(7, dtype="<u8").tobytes()
    (tmp_path / "data.bin").write_bytes(db)
    monkeypatch.chdir(tmp_path.parent)
    cfg = load_cfg(file)["worker"]
    worker = Worker(cfg)
    assert worker.shard_stop == worker.parameters.db_cols == 4
    assert (tmp_path / "data.bin").read_bytes() == db
    with pytest.raises(ValueError, match="flat database"):
        Worker(dict(cfg, entries=8))
    with pytest.raises(ValueError, match="exactly one"):
        Worker(dict(cfg, demo_seed=0))


def test_example_configuration_agrees():
    cfg = load_cfg(CFG / "flotilla.toml")["flotilla"]
    fleet = FlotillaClient(cfg)
    for ref, client in zip(cfg["worker_refs"], fleet.worker_clients, strict=True):
        node = load_cfg(CFG / f"worker.{ref['node_id']}.toml")
        worker = node["worker"]
        assert ref["address"] == "127.0.0.1:" + node["rpc"]["port"]
        assert (client.shard.start, client.shard.stop) == (
            worker["shard_start"],
            worker["shard_stop"],
        )
        for field in ("key", "entries", "bits_per_entry", "demo_seed"):
            assert worker[field] == cfg[field]
    assert load_database(cfg).size == 30000 * 55
