from __future__ import annotations
import json
from loop_middleware.memory.db import get_connection, init_db


class HGMem:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    async def init(self) -> None:
        await init_db(self.db_path)

    async def add_node(self, content: str, type_: str,
                       confidence: float = 0.5) -> int:
        conn = await get_connection(self.db_path)
        try:
            cur = await conn.execute(
                "INSERT INTO nodes (content, type, confidence) VALUES (?, ?, ?)",
                (content, type_, confidence))
            await conn.commit()
            return cur.lastrowid
        finally:
            await conn.close()

    async def get_node(self, node_id: int) -> dict:
        conn = await get_connection(self.db_path)
        try:
            cur = await conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,))
            row = await cur.fetchone()
            return dict(row) if row else {}
        finally:
            await conn.close()

    async def add_constraint(self, content: str) -> int:
        conn = await get_connection(self.db_path)
        try:
            cur = await conn.execute(
                "INSERT OR IGNORE INTO constraints (content) VALUES (?)", (content,))
            await conn.commit()
            return cur.lastrowid
        finally:
            await conn.close()

    async def get_all_constraints(self) -> list[dict]:
        conn = await get_connection(self.db_path)
        try:
            cur = await conn.execute("SELECT * FROM constraints")
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    async def rehydrate(self, min_confidence: float = 0.7) -> list[dict]:
        conn = await get_connection(self.db_path)
        try:
            cur = await conn.execute(
                "SELECT * FROM nodes WHERE confidence >= ? AND type = 'long_term'",
                (min_confidence,))
            return [dict(r) for r in await cur.fetchall()]
        finally:
            await conn.close()

    async def add_hyperedge(self, node_ids: list[int], relation: str) -> int:
        conn = await get_connection(self.db_path)
        try:
            cur = await conn.execute(
                "INSERT INTO hyperedges (node_ids, relation) VALUES (?, ?)",
                (json.dumps(node_ids), relation))
            await conn.commit()
            return cur.lastrowid
        finally:
            await conn.close()

    async def get_edges_for_node(self, node_id: int) -> list[dict]:
        conn = await get_connection(self.db_path)
        try:
            cur = await conn.execute("SELECT * FROM hyperedges")
            rows = await cur.fetchall()
            return [dict(r) for r in rows
                    if node_id in json.loads(r["node_ids"])]
        finally:
            await conn.close()


def build_rehydration_prompt(facts: list[dict]) -> str:
    if not facts:
        return ""
    lines = ["[SESSION CONTEXT — Architectural constraints from prior sessions:]"]
    lines += [f"• {f['content']}" for f in facts]
    return "\n".join(lines)
