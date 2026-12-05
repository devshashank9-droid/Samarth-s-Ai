"""Verification Test Suite for Samarth's AI Workbench Frontend API Server.

Tests:
- Test 1: Static file serving (GET / serves index.html, static css/js).
- Test 2: System status endpoint (GET /api/status).
- Test 3: Locally available models (GET /api/models).
- Test 4: Project directory tree endpoint (GET /api/tree).
- Test 5: Remembered files endpoint (GET /api/files).
- Test 6: Slash command /tree via POST /api/chat.
- Test 7: Slash command /files via POST /api/chat.
- Test 8: Slash command /status & /models via POST /api/chat.
- Test 9: Conversational chat with Sir honorific & identity compliance.
- Test 10: Session creation & history retrieval endpoints.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.server.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_1_serve_index_html(client):
    """Test 1: Verify root URL serves index.html with Samarth's AI brand elements."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Samarth's AI" in response.text
    assert "Devill KK" in response.text
    assert "/tree" in response.text
    assert "/files" in response.text


def test_2_system_status(client):
    """Test 2: Verify /api/status returns operational telemetry with qwen2.5-coder:latest as coding agent."""
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "Samarth's AI" in data["system_name"]
    assert "reasoning_model" in data
    assert data["coding_model"] == "qwen2.5-coder:latest"
    assert "remembered_files_count" in data


def test_3_available_models(client):
    """Test 3: Verify /api/models returns Ollama models."""
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert isinstance(data["models"], list)


def test_4_project_tree_endpoint(client):
    """Test 4: Verify /api/tree returns both ASCII tree and structured JSON tree, and supports target path."""
    response = client.get("/api/tree?max_depth=2")
    assert response.status_code == 200
    data = response.json()
    assert "ascii_tree" in data
    assert "json_tree" in data
    assert "backend" in data["ascii_tree"]
    assert data["json_tree"]["type"] == "directory"

    # Targeted tree for specific directory (only given folder should appear)
    res_backend = client.get("/api/tree?path=backend&max_depth=2")
    assert res_backend.status_code == 200
    b_data = res_backend.json()
    assert "backend/" in b_data["ascii_tree"]
    assert "frontend/" not in b_data["ascii_tree"]

    # Targeted tree for specific file
    res_file = client.get("/api/tree?path=run_frontend.py")
    assert res_file.status_code == 200
    f_data = res_file.json()
    assert "run_frontend.py [File]" in f_data["ascii_tree"]


def test_5_remembered_files_endpoint(client):
    """Test 5: Verify /api/files returns remembered files from persistent SQLite memory."""
    response = client.get("/api/files")
    assert response.status_code == 200
    data = response.json()
    assert "files" in data
    assert "count" in data
    assert isinstance(data["files"], list)


def test_6_chat_tree_command(client):
    """Test 6: Verify /tree command sent via POST /api/chat returns project tree and supports targeted paths."""
    response = client.post("/api/chat", json={"prompt": "/tree"})
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "FILE_SEARCH"
    assert "Project Directory Structure" in data["response_text"]
    assert "Sir" in data["response_text"]

    # Test /tree with specific folder name
    res_targeted = client.post("/api/chat", json={"prompt": "/tree backend"})
    assert res_targeted.status_code == 200
    t_data = res_targeted.json()
    assert t_data["intent"] == "FILE_SEARCH"
    assert "backend/" in t_data["response_text"]
    assert "frontend/" not in t_data["response_text"]


def test_7_chat_files_command(client):
    """Test 7: Verify /files command sent via POST /api/chat returns remembered file locations."""
    response = client.post("/api/chat", json={"prompt": "/files"})
    assert response.status_code == 200
    data = response.json()
    assert data["intent"] == "FILE_SEARCH"
    assert ("Remembered File Locations" in data["response_text"] or "no file locations" in data["response_text"])


def test_8_chat_status_and_models(client):
    """Test 8: Verify /status and /models return structured cards."""
    res_status = client.post("/api/chat", json={"prompt": "/status"})
    assert res_status.status_code == 200
    assert "System Status" in res_status.json()["response_text"]

    res_models = client.post("/api/chat", json={"prompt": "/models"})
    assert res_models.status_code == 200
    assert "Autonomous Coding Engine" in res_models.json()["response_text"]
    assert "qwen2.5-coder:latest" in res_models.json()["response_text"]


def test_9_session_lifecycle(client):
    """Test 9: Verify creating fresh session and retrieving history."""
    res_new = client.post("/api/sessions/new", json={})
    assert res_new.status_code == 200
    sid = res_new.json()["session_id"]
    assert sid.startswith("sess_")

    # Send a message to this session
    res_chat = client.post("/api/chat", json={"prompt": "Hello", "session_id": sid})
    assert res_chat.status_code == 200
    assert res_chat.json()["session_id"] == sid

    # Retrieve history
    res_hist = client.get(f"/api/sessions/{sid}/history")
    assert res_hist.status_code == 200
    history = res_hist.json()["messages"]
    assert len(history) >= 2


def test_10_pending_tickets_endpoint(client):
    """Test 10: Verify /api/tickets returns list of pending tickets."""
    response = client.get("/api/tickets")
    assert response.status_code == 200
    data = response.json()
    assert "tickets" in data
    assert "count" in data


def test_11_rag_status_and_reset_endpoints(client):
    """Test 11: Verify /api/rag/status and /api/rag/reset work as expected."""
    # Check status
    res = client.get("/api/rag/status")
    assert res.status_code == 200
    data = res.json()
    assert "total_chunks" in data
    assert "collection_name" in data
    assert "embedding_model" in data

    # Reset
    res_reset = client.post("/api/rag/reset")
    assert res_reset.status_code == 200
    assert res_reset.json()["total_chunks"] == 0


def test_12_targeted_tree_endpoints(client):
    """Test 12: Verify /api/tree works for specific directories and files."""
    # Test specific folder
    res = client.get("/api/tree?path=backend")
    assert res.status_code == 200
    data = res.json()
    assert "backend" in data["ascii_tree"]
    assert "orchestrator" in data["ascii_tree"]

    # Test specific file
    res_file = client.get("/api/tree?path=run_cli.py")
    assert res_file.status_code == 200
    assert "run_cli.py [File]" in res_file.json()["ascii_tree"]


def test_13_rag_chat_command(client):
    """Test 13: Verify /rag chat command returns RAG Knowledge Base status."""
    res = client.post("/api/chat", json={"prompt": "/rag"})
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "RAG_QUERY"
    assert "ChromaDB" in data["response_text"]

