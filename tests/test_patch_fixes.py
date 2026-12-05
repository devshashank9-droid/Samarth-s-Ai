"""Test suite verifying patch fixes for intent routing, file creation, and directory exploration.

Validates:
1. File creation on non-existent file paths via tickets with parent folder auto-creation.
2. Search files strictly excludes virtual environment internals (.venv, venu, etc.).
3. Authentic ASCII directory tree generator reads actual disk structure.
4. General culture/trivia queries are classified as GENERAL, not RAG_QUERY.
5. Directory tree / folder structure requests are classified as FILE_SEARCH with is_tree_request=True.
6. Standalone file generation requests (e.g. index.html) route to CODING rather than FILE_EDIT.
"""

from pathlib import Path
import pytest

from backend.orchestrator.router import IntentRouter, IntentType
from backend.tools.file_manager import FileManager


@pytest.fixture
def file_manager(tmp_path):
    return FileManager(base_dir=str(tmp_path))


@pytest.fixture
def router():
    return IntentRouter()


def test_1_new_file_creation_ticket(file_manager, tmp_path):
    """Fix 1: FILE_EDIT can create new files with parent directories upon ticket approval."""
    new_target = tmp_path / "deep" / "nested" / "index.html"
    assert not new_target.exists()

    # 1. Propose edit on non-existent file
    ticket = file_manager.propose_file_edit(
        file_path=new_target,
        new_content="<!DOCTYPE html><html><body><h1>Login</h1></body></html>",
        reason="Create login page",
    )

    assert ticket.is_new_file is True
    assert ticket.status == "PENDING"
    assert "Login" in ticket.diff_preview
    assert not new_target.exists()  # Ensure file not written before confirmation

    # 2. Confirm edit
    result = file_manager.confirm_file_edit(ticket.ticket_id, approved=True)
    assert result["success"] is True
    assert result["status"] == "APPLIED"
    assert result["is_new_file"] is True

    # 3. File and parents now exist
    assert new_target.exists()
    assert "Login" in new_target.read_text(encoding="utf-8")


def test_2_search_files_excludes_venvs():
    """Fix 2: search_files ignores .venv, venu, __pycache__, and site-packages."""
    project_root = Path.cwd()
    fm = FileManager(base_dir=project_root)

    matches = fm.search_files("*.py")
    assert len(matches) > 0

    # Ensure no matches originate from virtualenv internals
    for m in matches:
        p_lower = m.path.lower().replace("\\", "/")
        assert not p_lower.startswith(".venv/")
        assert not p_lower.startswith("venu/")
        assert "/site-packages/" not in p_lower
        assert "/lib/" not in p_lower or "/backend/" in p_lower


def test_3_list_directory_tree_local(file_manager, tmp_path):
    """Fix 3: list_directory_tree reads actual filesystem and returns clean ASCII tree."""
    # Build sample directory layout
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('app')", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "readme.txt").write_text("readme", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "secret.py").write_text("secret", encoding="utf-8")

    tree = file_manager.list_directory_tree(path=tmp_path, max_depth=2)

    assert "src/" in tree
    assert "app.py" in tree
    assert "docs/" in tree
    assert "readme.txt" in tree
    # Excluded directory must not appear
    assert ".venv" not in tree


def test_4_router_general_question_not_rag(router):
    """Fix 4: General world facts / singers are classified as GENERAL, not RAG_QUERY."""
    c1 = router.classify("Who is the singer of Bohemian Rhapsody?")
    assert c1.intent == IntentType.GENERAL

    c2 = router.classify("What is the capital of France?")
    assert c2.intent == IntentType.GENERAL


def test_5_router_folder_tree_request(router):
    """Fix 5: Requests for directory structure route to FILE_SEARCH with is_tree_request=True."""
    c = router.classify("Show me the project folder structure")
    assert c.intent == IntentType.FILE_SEARCH
    assert c.is_tree_request is True


def test_6_router_standalone_code_generation(router):
    """Fix 6: Requests to build a standalone file route to CODING, not FILE_EDIT."""
    c = router.classify("Write an HTML and JS login page index.html")
    assert c.intent == IntentType.CODING
    assert c.target_path == "index.html"
