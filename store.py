"""Persistent SQLite storage for Pipu (Short-Term Checkpointer + Long-Term BaseStore)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "pipu_memory.db"


class SqliteStore(BaseStore):
    """Disk-backed LangGraph BaseStore using SQLite (WAL mode, thread-safe)."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pipu_store (
                    namespace TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (namespace, key)
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        results: list[Result] = []
        with self._lock:
            for op in ops:
                if isinstance(op, GetOp):
                    results.append(self._handle_get(op))
                elif isinstance(op, PutOp):
                    self._handle_put(op)
                    results.append(None)
                elif isinstance(op, SearchOp):
                    results.append(self._handle_search(op))
                elif isinstance(op, ListNamespacesOp):
                    results.append(self._handle_list_namespaces(op))
                else:
                    raise ValueError(f"Unsupported store operation: {type(op)}")
            self._conn.commit()
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        ops_list = list(ops)
        return await asyncio.to_thread(self.batch, ops_list)

    def _handle_get(self, op: GetOp) -> Item | None:
        ns_json = json.dumps(list(op.namespace))
        row = self._conn.execute(
            "SELECT value, created_at, updated_at FROM pipu_store WHERE namespace = ? AND key = ?",
            (ns_json, op.key),
        ).fetchone()
        if not row:
            return None
        return Item(
            namespace=tuple(op.namespace),
            key=op.key,
            value=json.loads(row[0]),
            created_at=datetime.fromisoformat(row[1]),
            updated_at=datetime.fromisoformat(row[2]),
        )

    def _handle_put(self, op: PutOp) -> None:
        ns_json = json.dumps(list(op.namespace))
        if op.value is None:
            self._conn.execute(
                "DELETE FROM pipu_store WHERE namespace = ? AND key = ?",
                (ns_json, op.key),
            )
            return

        now_iso = datetime.now(timezone.utc).isoformat()
        val_json = json.dumps(dict(op.value))
        self._conn.execute(
            """
            INSERT INTO pipu_store (namespace, key, value, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            (ns_json, op.key, val_json, now_iso, now_iso),
        )

    def _handle_search(self, op: SearchOp) -> list[SearchItem]:
        prefix = tuple(op.namespace_prefix)
        rows = self._conn.execute(
            "SELECT namespace, key, value, created_at, updated_at FROM pipu_store ORDER BY updated_at DESC"
        ).fetchall()

        matched: list[SearchItem] = []
        query_lower = op.query.lower() if op.query else None

        for ns_str, key, val_str, created_str, updated_str in rows:
            ns_tuple = tuple(json.loads(ns_str))
            if len(ns_tuple) < len(prefix) or ns_tuple[: len(prefix)] != prefix:
                continue

            val_dict: dict[str, Any] = json.loads(val_str)

            # Optional dict key-value filter
            if op.filter and not all(val_dict.get(k) == v for k, v in op.filter.items()):
                continue

            # Optional keyword query filter
            score: float | None = None
            if query_lower:
                haystack = json.dumps(val_dict).lower()
                if query_lower not in haystack:
                    continue
                score = 1.0

            matched.append(
                SearchItem(
                    namespace=ns_tuple,
                    key=key,
                    value=val_dict,
                    created_at=datetime.fromisoformat(created_str),
                    updated_at=datetime.fromisoformat(updated_str),
                    score=score,
                )
            )

        return matched[op.offset : op.offset + op.limit]

    def _handle_list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        rows = self._conn.execute("SELECT DISTINCT namespace FROM pipu_store").fetchall()
        namespaces: list[tuple[str, ...]] = []
        for (ns_str,) in rows:
            ns = tuple(json.loads(ns_str))
            if op.max_depth is not None:
                ns = ns[: op.max_depth]
            if ns not in namespaces:
                namespaces.append(ns)
        return namespaces[op.offset : op.offset + op.limit]


def create_sqlite_persistence(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[SqliteSaver, SqliteStore]:
    """Open thread-safe WAL SQLite connections for both thread checkpoints and long-term store."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_conn = sqlite3.connect(str(path), check_same_thread=False)
    ckpt_conn.execute("PRAGMA journal_mode=WAL;")
    checkpointer = SqliteSaver(ckpt_conn)
    checkpointer.setup()

    store_conn = sqlite3.connect(str(path), check_same_thread=False)
    store = SqliteStore(store_conn)

    return checkpointer, store


_SHARED_STUDIO_SQLITE: SqliteStore | None = None


def get_shared_sqlite_store() -> SqliteStore:
    """Singleton SqliteStore pointing to pipu_memory.db for Studio <-> CLI sync."""
    global _SHARED_STUDIO_SQLITE
    if _SHARED_STUDIO_SQLITE is None:
        conn = sqlite3.connect(str(DEFAULT_DB_PATH), check_same_thread=False)
        _SHARED_STUDIO_SQLITE = SqliteStore(conn)
    return _SHARED_STUDIO_SQLITE


def is_studio_store(store: BaseStore) -> bool:
    """Return True when `store` is LangGraph Studio's in-memory runtime store."""
    mod = type(store).__module__
    return "langgraph_runtime" in mod or type(store).__name__ in (
        "BatchedStore",
        "DiskBackedInMemStore",
    )


def sync_studio_and_sqlite(
    studio_store: BaseStore, namespaces: list[tuple[str, ...]]
) -> SqliteStore:
    """Sync LangGraph Studio's runtime store from authoritative pipu_memory.db."""
    sql_store = get_shared_sqlite_store()
    for ns in namespaces:
        sql_items = {item.key: item for item in sql_store.search(ns)}
        studio_items = {item.key: item for item in studio_store.search(ns)}

        # Sync authoritative SQLite items -> Studio UI store
        for key, s_item in sql_items.items():
            if key not in studio_items or studio_items[key].value != s_item.value:
                studio_store.put(ns, key, s_item.value)

        # Remove stale Studio items that were deleted in SQLite
        for key in studio_items:
            if key not in sql_items:
                studio_store.delete(ns, key)

    return sql_store
