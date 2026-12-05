"""Unit tests for Persistent File Location Memory Store and Orchestrator Recall.

Verifies:
1. Recording file locations with language, action, and purpose.
2. Querying recent files in order of access.
3. Searching remembered files by query string.
4. Orchestrator intent routing and natural language response for file memory queries.
"""

import pytest

from backend.memory.file_memory import FileMemoryStore
from backend.orchestrator.agent import MasterOrchestrator


@pytest.fixture
def file_memory(tmp_path):
    return FileMemoryStore(db_path=tmp_path / "test_chat_history.db")


@pytest.fixture
def orchestrator():
    return MasterOrchestrator()


def test_1_record_and_get_recent_files(file_memory):
    """Test recording files and retrieving recent entries."""
    r1 = file_memory.record_file("main.cpp", language="cpp", action="CREATED", purpose="Sort algorithm")
    r2 = file_memory.record_file("index.html", language="html", action="CREATED", purpose="Login page")

    assert r1.file_name == "main.cpp"
    assert r1.language == "cpp"
    assert r2.file_name == "index.html"
    assert r2.language == "html"

    recent = file_memory.get_recent_files(limit=5)
    assert len(recent) == 2
    assert recent[0].file_name == "index.html"
    assert recent[1].file_name == "main.cpp"


def test_2_find_files_by_query(file_memory):
    """Test searching remembered files by query."""
    file_memory.record_file("server.js", language="javascript", action="CREATED", purpose="Express backend")
    file_memory.record_file("app.py", language="python", action="MODIFIED", purpose="Flask routes")

    results_js = file_memory.find_files("server")
    assert len(results_js) == 1
    assert results_js[0].file_name == "server.js"

    results_py = file_memory.find_files("python")
    assert len(results_py) == 1
    assert results_py[0].file_name == "app.py"


def test_3_find_by_name(file_memory):
    """Test finding exact or fuzzy file by name."""
    file_memory.record_file("config.json", language="json", action="SAVED_SCRIPT")
    found = file_memory.find_by_name("config.json")
    assert found is not None
    assert found.file_name == "config.json"


def test_4_format_memory_summary(file_memory):
    """Test formatted markdown table summary."""
    file_memory.record_file("algo.c", language="c", action="CREATED")
    summary = file_memory.format_memory_summary()
    assert "| `algo.c` | c | CREATED |" in summary


def test_5_orchestrator_file_recall_query(orchestrator):
    """Test that asking 'where did you save the file?' queries file memory and returns results."""
    # Seed file memory
    orchestrator.file_memory.record_file("test_saved_file.cpp", language="cpp", action="SAVED_SCRIPT")

    resp = orchestrator.process("where did you save the file?")
    assert resp.intent == "FILE_SEARCH"
    assert "test_saved_file.cpp" in resp.response_text
    assert resp.response_text.startswith("Sir")
