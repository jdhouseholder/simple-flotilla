import argparse
import asyncio
import math

import grpc
import numpy as np
from simple_pirate import simplepir
from simple_pirate.parameters import solve_system_parameters

from . import flotilla_pb2, flotilla_pb2_grpc, serde
from .load_cfg import load_cfg, load_database, shard_config


class WorkerError(RuntimeError):
    """A response is inconsistent with the requested fleet or snapshot."""


class WorkerClient:
    """Call a single worker with an already-sliced, unpadded query."""

    def __init__(self, worker_ref, *, shard=None, parameters=None, timeout=30.0):
        if (
            not isinstance(worker_ref.get("address"), str)
            or not worker_ref["address"].strip()
        ):
            raise ValueError("Each worker needs an address")
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("rpc_timeout must be positive and finite")
        self.worker_ref = worker_ref
        self.shard = shard
        self.timeout = timeout
        self.channel = None
        self._hint_shape = (
            (parameters.db_rows, parameters.lwe_secret_dimension)
            if parameters
            else None
        )

    @property
    def stub(self):
        # Create aio channels on the event loop that will use them.
        if self.channel is None:
            options = []
            if self._hint_shape:
                size = 4 * math.prod(self._hint_shape)
                overhead = self.shard.ByteSize() + 64 if self.shard else 4096
                options.append(("grpc.max_receive_message_length", size + overhead))
            self.channel = grpc.aio.insecure_channel(
                self.worker_ref["address"], options=options
            )
            self._stub = flotilla_pb2_grpc.WorkerServiceStub(self.channel)
        return self._stub

    def _decode(self, response, shape):
        if self.shard is not None and response.shard != self.shard:
            raise WorkerError(
                f"Unexpected shard configuration at {self.worker_ref['address']}"
            )
        if len(response.db_id_hash) != 32:
            raise WorkerError("Missing or invalid worker database identifier")
        if len(response.share) != 4 * math.prod(shape):
            raise WorkerError(f"Expected a uint32 share of shape {shape}")
        share = serde.uint32_ndarray_from_bytes(response.share).reshape(shape)
        return share, response.db_id_hash

    async def hint_share(self):
        if self._hint_shape is None:
            raise ValueError("Specify the expected hint dimensions")
        resp = await self.stub.Hint(flotilla_pb2.HintRequest(), timeout=self.timeout)
        return self._decode(resp, self._hint_shape)

    async def answer_share(self, query: np.ndarray):
        request = flotilla_pb2.AnswerRequest(query=serde.uint32_ndarray_to_bytes(query))
        resp = await self.stub.Answer(request, timeout=self.timeout)
        if self._hint_shape:
            rows = self._hint_shape[0]
        else:
            # A standalone WorkerClient can request an answer before its hint.
            rows = solve_system_parameters(
                resp.shard.entries, resp.shard.bits_per_entry
            ).db_rows
        return self._decode(resp, (rows, 1))

    async def hint(self, rows: int, lwe_secret_dim: int) -> np.ndarray:
        shape = (rows, lwe_secret_dim)
        if self._hint_shape is None:
            # An earlier standalone answer may have used the default gRPC limit.
            await self.close()
            self._hint_shape = shape
        if self._hint_shape != shape:
            raise ValueError("Inconsistent hint dimensions")
        hint, _ = await self.hint_share()
        return hint

    async def answer(self, query: np.ndarray) -> np.ndarray:
        answer, _ = await self.answer_share(query)
        return answer

    async def close(self):
        if self.channel is not None:
            await self.channel.close()
            self.channel = None


class FlotillaClient:
    def __init__(self, cfg):
        self.parameters = solve_system_parameters(
            entries=cfg["entries"], bits_per_entry=cfg["bits_per_entry"]
        )
        timeout = cfg.get("rpc_timeout", 30.0)
        self.worker_refs = [dict(ref) for ref in cfg["worker_refs"]]
        self.worker_clients = [
            WorkerClient(
                ref,
                shard=shard_config(cfg, ref, self.parameters),
                parameters=self.parameters,
                timeout=timeout,
            )
            for ref in self.worker_refs
        ]
        if len({ref["address"] for ref in self.worker_refs}) != len(self.worker_refs):
            raise ValueError("Each shard needs a distinct worker address")
        cursor = 0
        for worker in sorted(self.worker_clients, key=lambda w: w.shard.start):
            if worker.shard.start != cursor:
                raise ValueError("Worker ranges must cover each column exactly once")
            cursor = worker.shard.stop
        if cursor != self.parameters.db_cols:
            raise ValueError("Worker ranges must cover each column exactly once")

        self.key = cfg["key"].encode()
        self.db_id_hash = None
        self.offline_info = None
        self._offline_lock = asyncio.Lock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        await asyncio.gather(*(worker.close() for worker in self.worker_clients))

    async def _combine(self, calls):
        tasks = [asyncio.create_task(call) for call in calls]
        try:
            responses = await asyncio.gather(*tasks)
        except BaseException:
            # A partial sum is unusable. Cancel outstanding RPCs before retrying.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        snapshot = self.db_id_hash or responses[0][1]
        # Accumulate in Z/(2**32), without stacking all the hints into a copy.
        result = np.zeros_like(responses[0][0])
        for share, db_id_hash in responses:
            if db_id_hash != snapshot:
                raise WorkerError(
                    "Worker database differs from the other shares or cached hint"
                )
            result += share
        self.db_id_hash = snapshot
        return result

    async def get_offline_info(self):
        async with self._offline_lock:
            if self.offline_info is None:
                hint = await self._combine(w.hint_share() for w in self.worker_clients)
                self.offline_info = {"key": self.key, "hint": hint}
            return self.offline_info

    async def answer(self, query: np.ndarray) -> np.ndarray:
        serde.validate_query(query, self.parameters)
        return await self._combine(
            w.answer_share(query[w.shard.start : w.shard.stop])
            for w in self.worker_clients
        )

    # Older callers must use the same configured boundaries as the hint.
    answer_old = answer


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg_path", default="./cfg/flotilla.toml")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    cfg = load_cfg(args.cfg_path)["flotilla"]
    async with FlotillaClient(cfg) as fleet:
        info = await fleet.get_offline_info()
        client = simplepir.SimplePirClient(
            fleet.parameters,
            simplepir.OfflineData(A_key=info["key"], hint=info["hint"]),
        )
        state, query = client.query(args.index)
        answer = await fleet.answer(query)
        record = client.recover_large_record(state, answer)

    if "demo_seed" in cfg:
        words = fleet.parameters.db_entries_per_logical_entry
        expected = load_database(cfg).reshape(-1, words)[args.index]
        np.testing.assert_array_equal(record, expected)
        print(f"Verified demo record {args.index} ({words} words)")
    else:
        print([int(word) for word in record])


if __name__ == "__main__":
    asyncio.run(main())
