import argparse
import hashlib
from concurrent import futures

import grpc
import numpy as np
from simple_pirate import lib, simplepir, supa_fast
from simple_pirate.parameters import solve_system_parameters

from . import flotilla_pb2, flotilla_pb2_grpc, serde
from .load_cfg import load_cfg, load_database, shard_config


class Worker:
    def __init__(self, cfg):
        params = self.parameters = solve_system_parameters(
            entries=cfg["entries"], bits_per_entry=cfg["bits_per_entry"]
        )
        self.shard = shard_config(cfg, cfg, params)
        self.shard_start, self.shard_stop = self.shard.start, self.shard.stop

        # All workers currently load the same complete, little-endian word file.
        words = load_database(cfg)
        self.db_id_hash = hashlib.sha256(words).digest()
        db = simplepir.process_database(params, words)[
            :, self.shard_start : self.shard_stop
        ]

        # Center logical columns for the hint. Answers use unsigned packed digits.
        matrix = lib.shake_rand_rows(
            self.shard.key,
            self.shard_start,
            self.shard_stop,
            params.lwe_secret_dimension,
        )
        db -= params.plaintext_modulus // 2
        hint = supa_fast.matmul_u32_tiled(db, matrix)
        self._hint = serde.uint32_ndarray_to_bytes(hint)
        db += params.plaintext_modulus // 2
        self.db = lib.squish(
            db, basis=params.compression_basis, delta=params.compression_squishing
        )

    def hint(self) -> bytes:
        return self._hint

    def answer(self, query: bytes) -> bytes:
        width = self.shard_stop - self.shard_start
        if len(query) != 4 * width:
            raise ValueError(f"Expected {width} uint32 query elements")

        # Packing starts over at each shard boundary. Its last word can contain
        # unused slots even when the global database needs no padding.
        compression = self.parameters.compression_squishing
        vector = np.zeros((self.db.shape[1] * compression, 1), dtype=np.uint32)
        vector[:width, 0] = serde.uint32_ndarray_from_bytes(query)
        out = supa_fast.matvec_packed_fused(
            a=self.db,
            b=vector,
            basis=self.parameters.compression_basis,
            compression=compression,
        )
        return serde.uint32_ndarray_to_bytes(out.astype(np.uint32))


class WorkerService(flotilla_pb2_grpc.WorkerServiceServicer):
    def __init__(self, w):
        self.w = w

    def Hint(self, req, context):
        return flotilla_pb2.HintResponse(
            share=self.w.hint(), shard=self.w.shard, db_id_hash=self.w.db_id_hash
        )

    def Answer(self, req, context):
        try:
            share = self.w.answer(req.query)
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        return flotilla_pb2.AnswerResponse(
            share=share, shard=self.w.shard, db_id_hash=self.w.db_id_hash
        )


def create_server(worker):
    # One packed matvec already uses Numba's thread pool.
    width = worker.shard_stop - worker.shard_start
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=1),
        options=[
            ("grpc.max_receive_message_length", 4 * width + 16),
            ("grpc.so_reuseport", 0),
        ],
    )
    flotilla_pb2_grpc.add_WorkerServiceServicer_to_server(WorkerService(worker), server)
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg_path", default="./cfg/worker.0.toml")
    cfg = load_cfg(parser.parse_args().cfg_path)
    rpc = cfg["rpc"]
    address = f"{rpc.get('host', '127.0.0.1')}:{rpc['port']}"
    server = create_server(Worker(cfg["worker"]))
    server.add_insecure_port(address)
    server.start()
    print(f"Worker listening on {address}", flush=True)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(grace=1).wait()


if __name__ == "__main__":
    main()
