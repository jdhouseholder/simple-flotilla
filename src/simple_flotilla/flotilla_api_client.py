import httpx
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from simple_pirate.parameters import solve_system_parameters

from . import serde
from .flotilla_rest import (
    AnswerRequest,
    AnswerResponse,
    OfflineInfoResponse,
    OutOfBandResponse,
    answer_digest,
)


class FlotillaApiClient:
    """Pin a trusted raw public key to authenticate the HTTP coordinator."""

    def __init__(
        self, base_url: str, *, public_key: bytes | None = None, transport=None
    ):
        self._http = httpx.AsyncClient(
            base_url=base_url, transport=transport, timeout=60
        )
        self._public_key = public_key
        self.offline_info = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()

    async def close(self):
        await self._http.aclose()

    async def setup(self):
        key = self._public_key
        if key is None:
            # Demo mode trusts the first connection, then keeps that key.
            response = await self._http.get("out-of-band")
            response.raise_for_status()
            key = OutOfBandResponse.model_validate_json(response.content).pubkey

        response = await self._http.get("offline")
        response.raise_for_status()
        info = OfflineInfoResponse.model_validate_json(response.content)
        verifier = Ed25519PublicKey.from_public_bytes(key)
        digest = info.digest()
        verifier.verify(info.ed25519_signature, digest)

        params = solve_system_parameters(info.entries, info.bits_per_entry)
        if (info.rows, info.cols) != (params.db_rows, params.db_cols):
            raise ValueError("Inconsistent database dimensions")
        hint = serde.uint32_ndarray_from_bytes(info.hint).reshape(
            params.db_rows, params.lwe_secret_dimension
        )
        self.parameters = params
        self.db_id_hash = info.db_id_hash
        self._public_key = key
        self._verifier = verifier
        self._offline_digest = digest
        self.offline_info = {"key": info.key, "hint": hint}
        return self.offline_info

    def get_offline_info(self):
        return self.offline_info

    async def answer(self, query: np.ndarray) -> np.ndarray:
        if self.offline_info is None:
            raise RuntimeError("Call setup() before answering queries")
        serde.validate_query(query, self.parameters)
        request = AnswerRequest(query=serde.uint32_ndarray_to_bytes(query))
        response = await self._http.post("answer", json=request.model_dump(mode="json"))
        response.raise_for_status()
        result = AnswerResponse.model_validate_json(response.content)
        message = answer_digest(self._offline_digest, request.query, result.answer)
        self._verifier.verify(result.ed25519_signature, message)
        return serde.uint32_ndarray_from_bytes(result.answer).reshape(
            self.parameters.db_rows, 1
        )
