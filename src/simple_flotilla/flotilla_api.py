import os
from contextlib import asynccontextmanager

import grpc
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .flotilla import WorkerError
from .flotilla_rest import (
    AnswerRequest,
    AnswerResponse,
    FlotillaRestServer,
    OfflineInfoResponse,
    OutOfBandResponse,
)
from .load_cfg import load_cfg


def create_app(cfg=None, *, signing_key=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = (
            cfg
            if cfg is not None
            else load_cfg(os.getenv("FLOTILLA_CONFIG", "./cfg/flotilla.toml"))
        )
        server = FlotillaRestServer(config, signing_key=signing_key)
        app.state.server = server
        async with server.flotilla_client:
            yield

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(grpc.RpcError)
    @app.exception_handler(WorkerError)
    async def worker_error(request, exc):
        return JSONResponse(
            status_code=502,
            content={"detail": "Invalid or unavailable worker response"},
        )

    @app.get("/out-of-band")
    async def out_of_band(request: Request) -> OutOfBandResponse:
        return request.app.state.server.out_of_band()

    @app.get("/offline")
    async def get_offline_info(request: Request) -> OfflineInfoResponse:
        return await request.app.state.server.get_offline_info()

    @app.post("/answer")
    async def answer(req: AnswerRequest, request: Request) -> AnswerResponse:
        try:
            return await request.app.state.server.get_answer(req)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid query vector") from exc

    return app


app = create_app()
