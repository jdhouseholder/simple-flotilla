import hashlib
import struct
from typing import Annotated, Literal

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel, ConfigDict, Field

from . import serde
from .flotilla import FlotillaClient

Dimension = Annotated[int, Field(strict=True, gt=0, lt=1 << 64)]


class _WireModel(BaseModel):
    model_config = ConfigDict(
        ser_json_bytes="base64", val_json_bytes="base64", extra="forbid", frozen=True
    )


class OutOfBandResponse(_WireModel):
    pubkey: bytes = Field(min_length=32, max_length=32)


def _digest(label: bytes, *parts: bytes) -> bytes:
    """Frame variable-length fields unambiguously before signing."""
    digest = hashlib.sha256(label)
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.digest()


class OfflineInfo(_WireModel):
    domain: Literal["simple-flotilla/v1"] = "simple-flotilla/v1"
    key: bytes = Field(min_length=1)
    hint: bytes
    entries: Dimension
    bits_per_entry: Dimension
    rows: Dimension
    cols: Dimension
    db_id_hash: bytes = Field(min_length=32, max_length=32)

    def digest(self) -> bytes:
        dimensions = struct.pack(
            ">QQQQ", self.entries, self.bits_per_entry, self.rows, self.cols
        )
        return _digest(
            b"offline",
            self.domain.encode(),
            self.key,
            self.hint,
            dimensions,
            self.db_id_hash,
        )


class OfflineInfoResponse(OfflineInfo):
    ed25519_signature: bytes = Field(min_length=64, max_length=64)


class AnswerRequest(_WireModel):
    query: bytes


class AnswerResponse(_WireModel):
    answer: bytes
    ed25519_signature: bytes = Field(min_length=64, max_length=64)


def answer_digest(offline_digest: bytes, query: bytes, answer: bytes) -> bytes:
    return _digest(b"answer", offline_digest, query, answer)


class FlotillaRestServer:
    def __init__(self, cfg, flotilla_client=None, *, signing_key=None):
        self.flotilla_client = flotilla_client or FlotillaClient(cfg["flotilla"])
        self._signer = signing_key or Ed25519PrivateKey.generate()
        self._offline = None

    def out_of_band(self) -> OutOfBandResponse:
        return OutOfBandResponse(pubkey=self._signer.public_key().public_bytes_raw())

    async def get_offline_info(self) -> OfflineInfoResponse:
        info = await self.flotilla_client.get_offline_info()
        if self._offline is None:
            params = self.flotilla_client.parameters
            payload = OfflineInfo(
                key=info["key"],
                hint=serde.uint32_ndarray_to_bytes(info["hint"]),
                entries=params.entries,
                bits_per_entry=params.bits_per_entry
                * params.db_entries_per_logical_entry,
                rows=params.db_rows,
                cols=params.db_cols,
                db_id_hash=self.flotilla_client.db_id_hash,
            )
            self._offline_digest = payload.digest()
            self._offline = OfflineInfoResponse(
                **payload.model_dump(),
                ed25519_signature=self._signer.sign(self._offline_digest),
            )
        return self._offline

    async def get_answer(self, request: AnswerRequest) -> AnswerResponse:
        query = serde.uint32_ndarray_from_bytes(request.query).reshape(-1, 1)
        result = await self.flotilla_client.answer(query)
        if self._offline is None:
            await self.get_offline_info()
        answer = serde.uint32_ndarray_to_bytes(result)
        message = answer_digest(self._offline_digest, request.query, answer)
        return AnswerResponse(
            answer=answer, ed25519_signature=self._signer.sign(message)
        )
