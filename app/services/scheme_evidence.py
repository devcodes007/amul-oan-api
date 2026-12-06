"""Local immutable evidence objects, separate from the disposable scheme cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


class SchemeEvidenceError(RuntimeError):
    """Evidence could not be preserved or failed integrity verification."""


class SchemeEvidenceArchive:
    """Store content-addressed objects on a configured persistent volume.

    References contain only an object kind and digest, never an absolute path.
    Files are atomically published and verified on every read. This provides
    integrity checks, not protection from an administrator rewriting the archive.
    """

    _SUFFIXES = {
        "pdf": ".pdf",
        "html": ".html",
        "extraction": ".json",
        "snapshot": ".json",
    }

    def __init__(self, directory: str | Path) -> None:
        self.root = Path(directory).expanduser().resolve()

    def _path(self, reference: dict[str, str]) -> Path:
        if not isinstance(reference, dict):
            raise SchemeEvidenceError("Invalid evidence reference")
        kind, digest = reference.get("kind"), reference.get("sha256")
        if (
            not isinstance(kind, str)
            or kind not in self._SUFFIXES
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise SchemeEvidenceError("Invalid evidence reference")
        path = self.root / kind / f"{digest}{self._SUFFIXES[kind]}"
        if not path.resolve().is_relative_to(self.root):
            raise SchemeEvidenceError("Evidence reference leaves archive directory")
        return path

    def put(self, kind: str, data: bytes) -> dict[str, str]:
        reference = {"kind": kind, "sha256": hashlib.sha256(data).hexdigest()}
        path = self._path(reference)
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if self.read(reference) != data:
                    raise SchemeEvidenceError("Existing evidence does not match its digest")
                return reference
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except OSError as exc:
            raise SchemeEvidenceError("Cannot preserve scheme evidence") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as exc:
                    raise SchemeEvidenceError("Cannot clean up temporary evidence") from exc
        return reference

    def read(self, reference: dict[str, str]) -> bytes:
        path = self._path(reference)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise SchemeEvidenceError("Scheme evidence is unavailable") from exc
        if hashlib.sha256(data).hexdigest() != reference["sha256"]:
            raise SchemeEvidenceError("Scheme evidence checksum mismatch")
        return data

    def put_json(self, kind: str, value: dict[str, Any]) -> dict[str, str]:
        try:
            data = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise SchemeEvidenceError("Cannot serialize scheme evidence") from exc
        return self.put(kind, data)

    def read_json(self, reference: dict[str, str]) -> dict[str, Any]:
        try:
            value = json.loads(self.read(reference))
        except (ValueError, UnicodeError) as exc:
            raise SchemeEvidenceError("Invalid evidence JSON") from exc
        if not isinstance(value, dict):
            raise SchemeEvidenceError("Expected an evidence object")
        return value

    def snapshot(
        self,
        record: dict[str, Any],
        source: dict[str, str],
        extraction: dict[str, str],
        processing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_record = {k: v for k, v in record.items() if k not in {"evidence", "evidence_status"}}
        manifest = {
            "schema_version": 1,
            "source": source,
            "extraction": extraction,
            "record": clean_record,
            "processing": processing,
        }
        snapshot = self.put_json("snapshot", manifest)
        return {
            **clean_record,
            "evidence_status": "preserved",
            "evidence": {"source": source, "extraction": extraction, "snapshot": snapshot},
        }

    def recover(self, snapshot: dict[str, str]) -> dict[str, Any]:
        """Recover a historical record offline; do not write to Redis or serve it."""
        if snapshot.get("kind") != "snapshot":
            raise SchemeEvidenceError("Expected a snapshot reference")
        manifest = self.read_json(snapshot)
        try:
            source, extraction = manifest["source"], manifest["extraction"]
            record = manifest["record"]
            if manifest["schema_version"] != 1 or not isinstance(record, dict):
                raise SchemeEvidenceError("Unsupported snapshot schema")
            if source.get("kind") not in {"pdf", "html"} or extraction.get("kind") != "extraction":
                raise SchemeEvidenceError("Unexpected evidence object kind")
            self.read(source)
            extracted = self.read_json(extraction)
            if extracted.get("schema_version") != 1 or record.get("content_type") != source["kind"]:
                raise SchemeEvidenceError("Unsupported or inconsistent extraction schema")
            if extracted["source"] != source or record["content_hash"] != source["sha256"]:
                raise SchemeEvidenceError("Snapshot evidence belongs to a different source")
        except (KeyError, TypeError, AttributeError) as exc:
            raise SchemeEvidenceError("Incomplete snapshot evidence") from exc
        return {
            **record,
            "evidence_status": "preserved",
            "evidence": {"source": source, "extraction": extraction, "snapshot": snapshot},
        }

    def list_snapshots(self, *, scheme_url: str | None = None) -> list[dict[str, Any]]:
        """Discover recovery references even after the Redis cache is gone."""
        snapshots = []
        try:
            paths = sorted((self.root / "snapshot").glob("*.json"))
        except OSError as exc:
            raise SchemeEvidenceError("Cannot list scheme snapshots") from exc
        for path in paths:
            reference = {"kind": "snapshot", "sha256": path.stem}
            manifest = self.read_json(reference)
            record = manifest.get("record")
            if not isinstance(record, dict):
                raise SchemeEvidenceError("Invalid snapshot record")
            if scheme_url is None or record.get("scheme_url") == scheme_url:
                snapshots.append({
                    "reference": reference,
                    "scheme_url": record.get("scheme_url"),
                    "scheme_title": record.get("scheme_title"),
                    "observed_at": record.get("last_refreshed_at"),
                    "source_hash": record.get("content_hash"),
                })
        return snapshots
