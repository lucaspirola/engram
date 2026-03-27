import pytest
import tempfile
import os
from loop_middleware.memory.hgmem import HGMem


@pytest.fixture
async def db(tmp_path):
    mem = HGMem(str(tmp_path / "test.db"))
    await mem.init()
    return mem


@pytest.mark.asyncio
async def test_add_and_get_node(db):
    node_id = await db.add_node("auth.py uses JWT", "architectural_fact")
    node = await db.get_node(node_id)
    assert node["content"] == "auth.py uses JWT"


@pytest.mark.asyncio
async def test_add_constraint(db):
    await db.add_constraint("Do not use Python 2 syntax")
    constraints = await db.get_all_constraints()
    assert any(c["content"] == "Do not use Python 2 syntax" for c in constraints)


@pytest.mark.asyncio
async def test_rehydrate_returns_high_confidence_nodes(db):
    await db.add_node("JWT used for auth", "long_term", confidence=0.9)
    await db.add_node("Temp debug note", "task_level", confidence=0.2)
    nodes = await db.rehydrate(min_confidence=0.8)
    assert len(nodes) == 1
    assert "JWT" in nodes[0]["content"]


@pytest.mark.asyncio
async def test_add_hyperedge_links_nodes(db):
    n1 = await db.add_node("auth.py", "file")
    n2 = await db.add_node("uses JWT", "fact")
    await db.add_hyperedge([n1, n2], "relates_to")
    edges = await db.get_edges_for_node(n1)
    assert len(edges) >= 1
