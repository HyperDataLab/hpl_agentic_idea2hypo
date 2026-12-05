"""Durable completion receipts keyed by a parent-scoped upload identity."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from idea2hypothesis.storage.artifacts import write_json_atomic
from idea2hypothesis.storage.mirror import RunMirror
from idea2hypothesis.storage.runs import RunStore

_FILE = "external-receipt.json"


class ExternalUploadReceipts:
    def __init__(self, store: RunStore, mirror: RunMirror | None) -> None:
        self.store = store
        self.mirror = mirror

    async def read(self, key: str) -> dict[str, Any] | None:
        identifier = f"i2h-upload-{key}"
        path = self.store.run_dir(identifier) / _FILE
        if path.is_file():
            return json.loads(path.read_bytes())
        if self.mirror is None:
            return None
        listing = await self.mirror.list(identifier)
        if not listing or _FILE not in listing:
            return None
        data = await self.mirror.get(identifier, _FILE)
        if hashlib.sha256(data).hexdigest() != listing[_FILE]:
            raise OSError("external upload receipt does not match its digest")
        receipt = json.loads(data)
        write_json_atomic(path, receipt)
        return receipt

    async def write(self, key: str, receipt: dict[str, Any]) -> None:
        identifier = f"i2h-upload-{key}"
        path = self.store.run_dir(identifier) / _FILE
        if self.mirror is not None:
            data = json.dumps(receipt, ensure_ascii=False).encode("utf-8")
            await self.mirror.put(identifier, _FILE, data, hashlib.sha256(data).hexdigest())
        write_json_atomic(path, receipt)
