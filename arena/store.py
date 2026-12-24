"""Where results live: a folder on your PC, or the public website container in Azure Blob Storage."""

from __future__ import annotations

import json
from pathlib import Path


class Folder:
    def __init__(self, root: str):
        self.root = Path(root)

    def read(self, path: str) -> dict | None:
        f = self.root / path
        return json.loads(f.read_text("utf8")) if f.exists() else None

    def write(self, path: str, data: dict, once: bool = False) -> None:
        f = self.root / path
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "x" if once else "w", encoding="utf8", newline="\n") as out:
            out.write(dump(data))

    def names(self, prefix: str) -> list[str]:
        return sorted(p.stem for p in (self.root / prefix).glob("*.json"))


class Blob:
    """Signs in with the job's managed identity, so there is no key to store or leak."""

    def __init__(self, account_url: str, container: str = "$web"):
        from azure.identity import DefaultAzureCredential
        from azure.storage.blob import ContainerClient

        self.c = ContainerClient(account_url, container, credential=DefaultAzureCredential())

    def read(self, path: str) -> dict | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            return json.loads(self.c.download_blob(path).readall())
        except ResourceNotFoundError:
            return None

    def write(self, path: str, data: dict, once: bool = False) -> None:
        from azure.storage.blob import ContentSettings

        self.c.upload_blob(path, dump(data).encode(), overwrite=not once,
                           content_settings=ContentSettings(content_type="application/json", cache_control="public, max-age=60"))

    def names(self, prefix: str) -> list[str]:
        return sorted(b.name.rsplit("/", 1)[1].removesuffix(".json") for b in self.c.list_blobs(name_starts_with=prefix.rstrip("/") + "/"))


def dump(data: dict) -> str:
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def open_store(target: str):
    return Blob(target) if target.startswith("https://") else Folder(target)
