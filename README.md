# ⛵ Simple Flotilla

Simple Flotilla splits a [Simple PIRate](../simple-pirate) database by column.
Each gRPC worker computes part of the offline hint and part of each answer.
The client adds those shares and recovers the requested record locally.

## Run the three-worker demo

Use Python 3.12 or 3.14 and `uv`. Keep the current `simple-pirate` checkout
next to `simple-flotilla`. The project installs it as an editable dependency.

From `simple-flotilla`, start the workers in one terminal.

```sh
./launch_flotilla.sh
```

Once all three workers are listening on loopback ports 5000–5002, run the
lookup in another terminal.

```sh
uv run --locked -m simple_flotilla.flotilla --index 1020
```

The demo checks all 55 words of the record against the generated data.
It uses 30,000 records of 3,520 bits each. Indexes are zero-based.
Ctrl-C stops the workers. To start one separately, use
`uv run --locked -m simple_flotilla.worker --cfg_path cfg/worker.0.toml`.

## Look up a record from Python

```python
import asyncio

from simple_flotilla.flotilla import FlotillaClient
from simple_flotilla.load_cfg import load_cfg
from simple_pirate.simplepir import OfflineData, SimplePirClient


async def lookup(index):
    cfg = load_cfg("cfg/flotilla.toml")["flotilla"]
    async with FlotillaClient(cfg) as fleet:
        info = await fleet.get_offline_info()
        pir = SimplePirClient(
            fleet.parameters, OfflineData(A_key=info["key"], hint=info["hint"])
        )
        state, query = pir.query(index)
        answer = await fleet.answer(query)
        return pir.recover(state, answer)


record = asyncio.run(lookup(1020))
```

Reuse the fleet and the hint for the same database. Call `pir.query(index)`
afresh for every lookup. Keep `state` on the client. Only the query vector
goes to the fleet. `recover` returns a scalar for one word or a list for
larger records.

## Configure a database

* Set the same `entries`, `bits_per_entry` and `key` in the client and all
  worker TOMLs. The key is a public matrix seed. Generate a fresh one for a
  new setup with `uv run python -c 'import secrets; print(secrets.token_hex(32))'`.
* For real records, remove `demo_seed` from the client and replace it with
  `data_path = "accounts.bin"` in each worker. Paths are relative to the
  worker TOML. Every worker reads the **entire same immutable file** at setup.
  The file contains little-endian unsigned 64-bit words without a header.
  Records of 1–64 bits occupy one word each. Wider records must be a
  multiple of 64 bits and occupy consecutive words. The demo dimensions
  require exactly 13,200,000 bytes.
* Split the logical columns given by
  `solve_system_parameters(entries, bits_per_entry).db_cols` into disjoint
  half-open ranges `[shard_start, shard_stop)` covering every column once.
  Match each worker's range to its address in `cfg/flotilla.toml`.
  A stop of `-1` means the end. For example, `cfg/proof.top.toml` serves
  one full-width file named `cfg/treeTop.bin` on port 6000.
* The client checks the shard, seed, record dimensions, share sizes and
  SHA-256 digest of the database before accepting a result. Upgrade workers
  and clients together. Older workers omit this metadata. After replacing
  a database, restart the fleet and any HTTP coordinator and get a fresh
  hint with a new client. The optional `flotilla.rpc_timeout` sets a per-call
  deadline in seconds and defaults to 30.

## Optional HTTP coordinator

With the workers running, start one coordinator process.

```sh
uv run --locked uvicorn simple_flotilla.flotilla_api:app --host 127.0.0.1 --port 8000
```

Set `FLOTILLA_CONFIG` to select a different client TOML. In the Python
example, import `FlotillaApiClient` from `simple_flotilla.flotilla_api_client`,
use `async with FlotillaApiClient("http://127.0.0.1:8000") as fleet`, and
replace the offline call with `info = await fleet.setup()`.

The API transports binary fields as URL-safe base64 in JSON. The coordinator
signs the offline data and binds each answer to that data and the query with
[Ed25519](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/).
The demo generates an ephemeral key and trusts the first connection to
`/out-of-band`. To authenticate a known coordinator, pass a stable
`Ed25519PrivateKey` to `create_app(cfg, signing_key=...)` and independently
provision its 32 raw public-key bytes to `FlotillaApiClient(..., public_key=...)`.
A valid signature establishes the signer's endorsement. Correct computation
and database freshness still require trust in the service.

## Correctness and query privacy

For a database block `D_i`, the worker takes matching rows `A_i` of the
public matrix and a matching slice `q_i` of the query. With
`c = plaintext_modulus // 2`, it contributes `(D_i - c) @ A_i` to the
hint and `D_i @ q_i` to the answer. Summing in `uint32` gives the unsharded
products modulo `2**32`. Each worker pads its own final packed word with
zeros. The client applies the centering correction once during recovery.

The coordinator sees one ordinary SimplePIR query. Every worker receives
a fixed slice on every query. Even if the workers pool their slices, they
obtain only that same query. Slicing and padding depend on public dimensions.
Thus the [SimplePIR query-privacy argument](https://eprint.iacr.org/2022/949.pdf#page=21)
carries over under its decisional LWE assumption, suitable parameters,
honest public-matrix generation and fresh independent secrets and errors.
This implementation also relies on Simple PIRate's seeded expansion and
sampler. Functional tests cannot establish a concrete security level.

Request timing, sizes and endpoints remain visible. PIR provides no database
secrecy against clients or side-channel protection. The worker RPCs use
plaintext gRPC and bind to loopback by default. Snapshot checks detect
inconsistent configurations. A malicious worker can misreport metadata or
return incorrect shares. Use trusted workers and authenticated, encrypted
transport before crossing a trust boundary. See the [gRPC authentication
guide](https://grpc.io/docs/guides/auth/).

## Verify changes

```sh
uv run --locked pytest -q
uv run --locked pytest -m slow
uv run --locked ruff check .
uv run --locked ruff format --check .
uv build
```

The default suite compares shard sums with unsharded matrix products
and exercises real loopback gRPC workers plus the HTTP API. The optional
slow suite checks all 16,777 columns of the demo layout and five
million-record databases. It issues one fresh query per column, then checks
all rows and packed fields locally. It uses up to eight client processes.
Regenerate the protobuf bindings with `./src/simple_flotilla/bin/gen-protos.sh`.
