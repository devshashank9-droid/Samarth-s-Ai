"""Comprehensive Verification Test Suite for Sovereign AI Workbench.

Covers:
- Test 1: OllamaClient connectivity to local Ollama.
- Test 2: CodeExecutor valid Python script execution & output capture.
- Test 3: CodeExecutor timeout enforcement on infinite loops.
- Test 4: CodingAgent autonomous self-repair on deliberately broken script.
- Test 5: ChromaDB document insertion and cosine similarity search via local embeddings.
- Test 6: Universal Document Extractor (Word, Excel, Text, and chunking).
- Test 7: FileManager search, inspect, propose edit ticket, backup, and confirmation.
- Test 8: ChatHistory SQLite session persistence, message logging, and retrieval.
- Test 9: MasterOrchestrator intent classification and subsystem dispatch.
"""

from pathlib import Path
import pytest
import docx
import openpyxl

from backend.coding_agent import AutonomousCodingAgent
from backend.document.extractor import DocumentExtractor, chunk_text
from backend.memory.chat_history import ChatHistoryStore
from backend.models.ollama_client import OllamaClient
from backend.models.registry import get_default_registry
from backend.orchestrator.agent import IntentType, MasterOrchestrator
from backend.rag.vector_store import VectorStore
from backend.tools.code_executor import ASTSecurityValidator, CodeExecutor
from backend.tools.file_manager import FileManager


@pytest.fixture
def ollama_client():
    return OllamaClient()


@pytest.fixture
def executor(tmp_path):
    return CodeExecutor(workspace_dir=str(tmp_path / "sandbox"))


@pytest.fixture
def vector_store(tmp_path, ollama_client):
    return VectorStore(
        persist_directory=str(tmp_path / "chroma_db"),
        ollama_client=ollama_client,
    )


@pytest.fixture
def file_manager(tmp_path):
    return FileManager(base_dir=str(tmp_path))


@pytest.fixture
def chat_history(tmp_path):
    return ChatHistoryStore(db_path=str(tmp_path / "test_history.db"))


def test_1_ollama_client_connectivity(ollama_client):
    """Test 1: Verify OllamaClient can connect to local Ollama server without errors."""
    assert ollama_client.is_alive() is True
    models = ollama_client.list_models()
    assert len(models) > 0

    # Ensure key models exist
    assert any("qwen2.5-coder" in m.lower() for m in models)
    assert any("nomic-embed-text" in m.lower() for m in models)


def test_2_code_executor_success(executor):
    """Test 2: Verify CodeExecutor executes valid Python scripts and captures output."""
    script = """
import sys

def compute():
    values = [x * 2 for x in range(5)]
    print(f"OUTPUT: {values}")

if __name__ == '__main__':
    compute()
"""
    result = executor.execute(script, filename="compute.py")

    assert result.success is True
    assert result.exit_code == 0
    assert "OUTPUT: [0, 2, 4, 6, 8]" in result.stdout
    assert result.duration_seconds > 0.0
    assert result.timed_out is False
    assert result.security_violation is None


def test_3_code_executor_timeout(executor):
    """Test 3: Verify CodeExecutor enforces timeout limit on infinite loops."""
    hanging_script = """
import time

while True:
    time.sleep(0.05)
"""
    # Enforce strict 1-second timeout
    result = executor.execute(hanging_script, filename="hang.py", custom_timeout=1)

    assert result.success is False
    assert result.timed_out is True
    assert result.exit_code == -1
    assert "timed out" in result.stderr.lower()


def test_4_coding_agent_self_repair(executor, ollama_client):
    """Test 4: Verify CodingAgent autonomous self-repair on a deliberately broken script."""
    broken_code = """
def divide_values(a: int, b: int) -> float:
    # Deliberate division by zero error
    return a / b

if __name__ == '__main__':
    val = divide_values(50, 0)
    print("RESULT:", val)
"""
    # Initial execution fails
    initial_res = executor.execute(broken_code, filename="broken.py")
    assert initial_res.success is False
    assert "ZeroDivisionError" in initial_res.stderr

    # Autonomous self-repair cycle using qwen2.5-coder
    agent = AutonomousCodingAgent(
        ollama_client=ollama_client,
        executor=executor,
    )
    prompt = "Safely divide two numbers. If divisor is 0, return 0.0 and print 'RESULT: 0.0'."

    diagnosis, repaired_code = agent.diagnose_and_repair(
        user_prompt=prompt,
        failing_code=broken_code,
        execution_result=initial_res,
        attempt=1,
    )

    assert diagnosis is not None
    assert len(diagnosis) > 0
    assert len(repaired_code) > 0

    # Sandboxed execution of repaired script
    repaired_res = executor.execute(repaired_code, filename="repaired.py")
    assert repaired_res.success is True
    assert repaired_res.exit_code == 0
    assert "RESULT:" in repaired_res.stdout


def test_5_chromadb_document_insertion_and_search(vector_store):
    """Test 5: Verify ChromaDB document insertion and cosine similarity search via nomic-embed-text."""
    docs = [
        "Project Vanguard is an air-gapped sovereign AI system developed for defense data processing.",
        "The standard protocol for hydraulic system maintenance requires monthly pressure validation.",
        "Python 3.14 includes improved interpreter performance and enhanced typing constructs.",
    ]
    metas = [
        {"domain": "defense", "doc_id": "vanguard-01"},
        {"domain": "maintenance", "doc_id": "maint-42"},
        {"domain": "software", "doc_id": "py-314"},
    ]

    # Index documents into persistent ChromaDB
    doc_ids = vector_store.add_documents(documents=docs, metadatas=metas)
    assert len(doc_ids) == 3
    assert vector_store.count() == 3

    # Query similarity for defense-related topic
    results = vector_store.query_similar("air-gapped defense system", top_k=1)
    assert len(results) == 1
    assert "Project Vanguard" in results[0].content
    assert results[0].metadata.get("domain") == "defense"
    assert results[0].distance is not None
    assert results[0].distance < 0.8  # Cosine distance to relevant document


def test_6_universal_document_extractor(tmp_path):
    """Test 6: Verify Universal Document Extraction & Chunking on Word, Excel, and Text."""
    extractor = DocumentExtractor()

    # 1. Word (.docx)
    docx_file = tmp_path / "sample.docx"
    doc = docx.Document()
    doc.add_paragraph("Sovereign AI Manual Section 1. Overview of operations.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Component"
    table.rows[0].cells[1].text = "Status"
    table.rows[1].cells[0].text = "AirGap"
    table.rows[1].cells[1].text = "Enforced"
    doc.save(str(docx_file))

    docx_sections = extractor.extract_file(docx_file)
    assert len(docx_sections) >= 2
    assert "Section 1" in docx_sections[0]["content"]
    assert "AirGap | Enforced" in docx_sections[1]["content"]

    # 2. Excel (.xlsx)
    xlsx_file = tmp_path / "sample.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Telemetry"
    ws.append(["Timestamp", "Sensor", "Value"])
    ws.append(["2026-09-13", "Temp", "23.5"])
    wb.save(str(xlsx_file))

    xlsx_sections = extractor.extract_file(xlsx_file)
    assert len(xlsx_sections) >= 1
    assert "Telemetry" in xlsx_sections[0]["content"]
    assert "Temp | 23.5" in xlsx_sections[0]["content"]

    # 3. Text Chunking
    chunks = chunk_text(
        text="The quick brown fox jumps over the lazy dog repeatedly to test overlapping text chunking algorithms.",
        chunk_size=35,
        overlap=10,
    )
    assert len(chunks) > 1
    assert all(len(c.content) <= 35 for c in chunks)


def test_7_file_manager_safety_and_tickets(file_manager, tmp_path):
    """Test 7: Verify FileManager search, inspection, proposal ticket, backup, and confirmation."""
    target_file = tmp_path / "sub" / "config.txt"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text("MODE=DEVELOPMENT\nDEBUG=TRUE\n", encoding="utf-8")

    # 1. Search
    found = file_manager.search_files("config.txt", root_dir=tmp_path)
    assert len(found) >= 1
    assert "config.txt" in found[0].path

    # 2. Inspect
    inspection = file_manager.inspect_file(target_file)
    assert inspection.exists is True
    assert inspection.total_lines == 2
    assert "MODE=DEVELOPMENT" in inspection.preview

    # 3. Propose Edit
    ticket = file_manager.propose_file_edit(
        file_path=target_file,
        new_content="MODE=PRODUCTION\nDEBUG=FALSE\n",
        reason="Promoting configuration to production",
    )
    assert ticket.ticket_id.startswith("TKT-")
    assert ticket.status == "PENDING"
    assert "MODE=PRODUCTION" in ticket.diff_preview

    # Verify file was NOT modified before confirmation
    assert target_file.read_text(encoding="utf-8") == "MODE=DEVELOPMENT\nDEBUG=TRUE\n"

    # 4. Confirm Edit (Approved)
    res = file_manager.confirm_file_edit(ticket.ticket_id, approved=True)
    assert res["success"] is True
    assert res["status"] == "APPLIED"

    # Verify modifications and backup
    assert target_file.read_text(encoding="utf-8") == "MODE=PRODUCTION\nDEBUG=FALSE\n"
    backup_file = target_file.with_name(f"{target_file.name}.bak")
    assert backup_file.exists()
    assert backup_file.read_text(encoding="utf-8") == "MODE=DEVELOPMENT\nDEBUG=TRUE\n"


def test_8_chat_history_sqlite(chat_history):
    """Test 8: Verify SQLite-backed local chat history storage and retrieval."""
    sid = chat_history.create_session("Mission Alpha")
    assert sid.startswith("sess_")

    # Save messages
    m1 = chat_history.save_message(
        session_id=sid,
        role="user",
        content="Analyze server telemetry log",
    )
    assert m1 > 0

    m2 = chat_history.save_message(
        session_id=sid,
        role="assistant",
        content="Telemetry log shows normal status.",
        model_used="llama3.1:latest",
        tools_invoked=["FileManager.inspect_file"],
    )
    assert m2 > m1

    # Retrieve history
    history = chat_history.get_session_history(sid)
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[0].content == "Analyze server telemetry log"
    assert history[1].role == "assistant"
    assert history[1].model_used == "llama3.1:latest"
    assert "FileManager.inspect_file" in history[1].tools_invoked

    # List sessions
    sessions = chat_history.list_sessions()
    assert any(s.session_id == sid for s in sessions)


def test_9_master_orchestrator_routing(ollama_client, executor, vector_store, file_manager, chat_history):
    """Test 9: Verify MasterOrchestrator heuristic and structured classification & routing."""
    orchestrator = MasterOrchestrator(
        ollama_client=ollama_client,
        coding_agent=AutonomousCodingAgent(ollama_client=ollama_client, executor=executor),
        vector_store=vector_store,
        file_manager=file_manager,
        chat_history=chat_history,
    )

    # Heuristic classifications
    c_code = orchestrator._heuristic_classify("Write Python function to compute moving average")
    assert c_code.intent == IntentType.CODING

    c_rag = orchestrator._heuristic_classify("Search knowledge base for operating procedures in document manual")
    assert c_rag.intent == IntentType.RAG_QUERY

    c_file = orchestrator._heuristic_classify("Search file *.json in the workspace")
    assert c_file.intent == IntentType.FILE_SEARCH

    # Presentation / speech script classifications (must route to GENERAL, not CODING)
    c_pitch = orchestrator._heuristic_classify(
        "i am making a project naksha ai and it helps to minimize the errors showing the same things at the different cordinates and willso i wanted u to give me the xomplte script to explain it the judges"
    )
    assert c_pitch.intent == IntentType.GENERAL

    c_speech = orchestrator._heuristic_classify("write a presentation script for hackathon to explain to judges")
    assert c_speech.intent == IntentType.GENERAL

    c_essay = orchestrator._heuristic_classify("write an essay on artificial intelligence")
    assert c_essay.intent == IntentType.GENERAL

    # Process a file search request end-to-end
    resp = orchestrator.process("Search file *.txt in the project directory")
    assert resp.intent == IntentType.FILE_SEARCH
    assert resp.session_id is not None
    assert "FileManager" in resp.tools_invoked[0]
