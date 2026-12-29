import httpx
import numpy as np
import pytest
import pytest_asyncio
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from simple_pirate.simplepir import OfflineData, SimplePirClient

from simple_flotilla.flotilla_api import create_app
from simple_flotilla.flotilla_api_client import FlotillaApiClient
from simple_flotilla.flotilla_rest import (
    AnswerRequest,
    AnswerResponse,
    OfflineInfoResponse,
)

BASE_URL = "http://test"


@pytest_asyncio.fixture
async def gateway(start_fleet):
    cfg, data, workers = start_fleet(11, 128)
    signer = Ed25519PrivateKey.generate()
    app = create_app({"flotilla": cfg}, signing_key=signer)
    async with app.router.lifespan_context(app):
        yield (
            httpx.ASGITransport(app=app),
            signer.public_key().public_bytes_raw(),
            data,
            workers,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("pin", [False, True])
async def test_http_to_grpc_lookup(gateway, pin):
    transport, key, data, _ = gateway
    async with FlotillaApiClient(
        BASE_URL, public_key=key if pin else None, transport=transport
    ) as api:
        with pytest.raises(RuntimeError, match="setup"):
            await api.answer(np.zeros((1, 1), dtype=np.uint32))
        info = await api.setup()
        assert api.get_offline_info() is info
        pir = SimplePirClient(api.parameters, OfflineData(info["key"], info["hint"]))
        for index in [0, 1, 5, 10]:
            state, query = pir.query(index)
            result = await api.answer(query)
            np.testing.assert_array_equal(
                pir.recover(state, result), data[index], strict=True
            )


@pytest.mark.asyncio
async def test_untrusted_signer(gateway):
    transport, _, _, _ = gateway
    wrong_key = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    async with FlotillaApiClient(
        BASE_URL, public_key=wrong_key, transport=transport
    ) as api:
        with pytest.raises(InvalidSignature):
            await api.setup()
        assert api.get_offline_info() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/offline", "/answer"])
async def test_signatures_cover_payloads(gateway, path):
    transport, key, _, _ = gateway

    async def modify(request):
        response = await transport.handle_async_request(request)
        if request.url.path != path:
            return response
        raw = await response.aread()
        if path == "/offline":
            info = OfflineInfoResponse.model_validate_json(raw)
            changed = info.model_copy(update={"hint": bytes(len(info.hint))})
        else:
            answer = AnswerResponse.model_validate_json(raw)
            changed = answer.model_copy(update={"answer": bytes(len(answer.answer))})
        return httpx.Response(200, content=changed.model_dump_json())

    async with FlotillaApiClient(
        BASE_URL, public_key=key, transport=httpx.MockTransport(modify)
    ) as api:
        if path == "/offline":
            with pytest.raises(InvalidSignature):
                await api.setup()
        else:
            info = await api.setup()
            pir = SimplePirClient(
                api.parameters, OfflineData(info["key"], info["hint"])
            )
            with pytest.raises(InvalidSignature):
                await api.answer(pir.query(1)[1])


@pytest.mark.asyncio
async def test_reply_for_another_query_is_rejected(gateway):
    transport, key, _, _ = gateway
    previous = None

    async def replay(request):
        nonlocal previous
        if request.url.path != "/answer":
            return await transport.handle_async_request(request)
        if previous is None:
            response = await transport.handle_async_request(request)
            previous = await response.aread()
        return httpx.Response(200, content=previous)

    async with FlotillaApiClient(
        BASE_URL, public_key=key, transport=httpx.MockTransport(replay)
    ) as api:
        info = await api.setup()
        pir = SimplePirClient(api.parameters, OfflineData(info["key"], info["hint"]))
        await api.answer(pir.query(0)[1])
        with pytest.raises(InvalidSignature):
            await api.answer(pir.query(1)[1])


@pytest.mark.asyncio
async def test_http_reports_bad_input_and_worker_errors(gateway):
    transport, _, _, workers = gateway
    async with httpx.AsyncClient(base_url=BASE_URL, transport=transport) as http:
        for raw in [b"", b"\xff", bytes(4)]:
            response = await http.post(
                "answer", json=AnswerRequest(query=raw).model_dump(mode="json")
            )
            assert response.status_code == 422
        assert (await http.post("answer", json={"unexpected": "x"})).status_code == 422
        workers[-1].db_id_hash = bytes(32)
        assert (await http.get("offline")).status_code == 502
