"""Small persistent transition cache for ABIDES-FKMM runtime transitions.

This module is a runtime acceleration helper only.  It stores deterministic
transition results under a caller-provided namespace and key.  Cache misses
fall back to the simulator, so deleting cache files changes speed, not rewards
or transition correctness.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sqlite3
import threading
from pathlib import Path
from typing import Any


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return dict(value.__dict__)
        except Exception:
            pass
    return repr(value)


def stable_config_hash(payload: Any) -> str:
    """Return a deterministic SHA256 hash for config-like Python objects."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PersistentTransitionCache:
    """SQLite-backed pickle cache for deterministic transition results."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        namespace: str,
        *,
        writer_mode: str = "process_isolated",
        busy_timeout_ms: int = 60_000,
        write_batch_size: int = 256,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.namespace = str(namespace)
        self.writer_mode = str(writer_mode or "process_isolated")
        self.busy_timeout_ms = max(1, int(busy_timeout_ms))
        self.write_batch_size = max(1, int(write_batch_size))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._hits = 0
        self._misses = 0
        self._stores = 0
        self._errors = 0
        self._conn = sqlite3.connect(
            str(self.path),
            timeout=float(self.busy_timeout_ms) / 1000.0,
            isolation_level=None,
        )
        self._conn.execute(f"PRAGMA busy_timeout={int(self.busy_timeout_ms)}")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS transition_cache ("
            "namespace TEXT NOT NULL, "
            "key_hash TEXT NOT NULL, "
            "key_blob BLOB NOT NULL, "
            "value_blob BLOB NOT NULL, "
            "PRIMARY KEY(namespace, key_hash)"
            ")"
        )

    @staticmethod
    def _encode(obj: Any) -> bytes:
        return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def _key_hash(cls, key: Any) -> tuple[str, bytes]:
        key_blob = cls._encode(key)
        return hashlib.sha256(key_blob).hexdigest(), key_blob

    def get(self, key: Any) -> Any | None:
        if self._closed:
            return None
        key_hash, _key_blob = self._key_hash(key)
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT value_blob FROM transition_cache WHERE namespace=? AND key_hash=?",
                    (self.namespace, key_hash),
                ).fetchone()
            if row is None:
                self._misses += 1
                return None
            self._hits += 1
            return pickle.loads(row[0])
        except Exception:
            self._errors += 1
            return None

    def put(self, key: Any, value: Any) -> None:
        if self._closed:
            return
        if self.writer_mode.lower() in {"readonly", "read_only", "disabled"}:
            return
        try:
            key_hash, key_blob = self._key_hash(key)
            value_blob = self._encode(value)
            with self._lock:
                self._conn.execute(
                    "INSERT OR REPLACE INTO transition_cache(namespace, key_hash, key_blob, value_blob) "
                    "VALUES (?, ?, ?, ?)",
                    (self.namespace, key_hash, key_blob, value_blob),
                )
            self._stores += 1
        except Exception:
            self._errors += 1

    def put_many(self, entries: list[tuple[Any, Any]]) -> None:
        """Store a deterministic batch in one SQLite transaction.

        Encoding is identical to repeated ``put`` calls; only transaction
        boundaries change.  This is important for dense counterfactual tables,
        where autocommitting thousands of independent rows is pure I/O
        overhead and does not strengthen durability or semantics.
        """

        if self._closed or not entries:
            return
        if self.writer_mode.lower() in {"readonly", "read_only", "disabled"}:
            return
        try:
            encoded = []
            for key, value in entries:
                key_hash, key_blob = self._key_hash(key)
                encoded.append(
                    (self.namespace, key_hash, key_blob, self._encode(value))
                )
            with self._lock:
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._conn.executemany(
                        "INSERT OR REPLACE INTO transition_cache"
                        "(namespace, key_hash, key_blob, value_blob) "
                        "VALUES (?, ?, ?, ?)",
                        encoded,
                    )
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise
            self._stores += len(encoded)
        except Exception:
            self._errors += 1

    def stats(self) -> dict[str, int | str]:
        row_count = 0
        if not self._closed:
            try:
                with self._lock:
                    row = self._conn.execute(
                        "SELECT COUNT(*) FROM transition_cache WHERE namespace=?",
                        (self.namespace,),
                    ).fetchone()
                row_count = int(row[0]) if row is not None else 0
            except Exception:
                self._errors += 1
        return {
            "persistent_transition_cache_enabled": 1,
            "persistent_transition_cache_path": self.path.name,
            "persistent_transition_cache_namespace": self.namespace,
            "persistent_transition_cache_writer_mode": self.writer_mode,
            "persistent_transition_cache_busy_timeout_ms": int(self.busy_timeout_ms),
            "persistent_transition_cache_write_batch_size": int(self.write_batch_size),
            "persistent_transition_cache_hits": int(self._hits),
            "persistent_transition_cache_misses": int(self._misses),
            "persistent_transition_cache_stores": int(self._stores),
            "persistent_transition_cache_errors": int(self._errors),
            "persistent_transition_cache_entries": int(row_count),
        }

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            try:
                self._conn.close()
            finally:
                self._closed = True

    def __enter__(self) -> "PersistentTransitionCache":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
