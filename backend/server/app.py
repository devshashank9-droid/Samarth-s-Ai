"""FastAPI Web Server for Samarth's AI Workbench Frontend.

Provides RESTful API and WebSocket / SSE streaming endpoints for:
- Chat interactions, coding reports, and world knowledge
- Real-time slash commands (/tree, /files, /status, /models, /new, /clear, etc.)
- Interactive visual project directory tree
- Persistent remembered file locations explorer
- RAG document upload and ChromaDB indexing
- Human-in-the-loop file edit ticket confirmations
- Speech-to-Text and Text-to-Speech voice interfaces
- Complete session management and history retrieval
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.document.extractor import DocumentExtractor
from backend.orchestrator.agent import MasterOrchestrator
from backend.tools.voice_interface import VoiceInterface

logger = logging.getLogger(__name__)

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Samarth's AI Workbench API",
    description="Backend API for Samarth's AI Sovereign Workbench & Web UI",
    version="2.0.0",
)

# Enable CORS for local web development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Subsystems Singleton
orchestrator: Optional[MasterOrchestrator] = None
extractor: Optional[DocumentExtractor] = None
voice_interface: Optional[VoiceInterface] = None


def get_orchestrator() -> MasterOrchestrator:
    global orchestrator
    if orchestrator is None:
        orchestrator = MasterOrchestrator()
    return orchestrator


def get_extractor() -> DocumentExtractor:
    global extractor
    if extractor is None:
        extractor = DocumentExtractor()
    return extractor


def get_voice() -> Optional[VoiceInterface]:
    global voice_interface
    if voice_interface is None:
        try:
            voice_interface = VoiceInterface()
        except Exception as e:
            logger.warning("Could not initialize local voice interface: %s", e)
            voice_interface = None
    return voice_interface


# ---------------------------------------------------------
# Request & Response Models
# ---------------------------------------------------------


class ChatRequest(BaseModel):
    prompt: str = Field(..., description="User query or slash command")
    session_id: Optional[str] = Field(default=None, description="Active session ID")


class ChatResponse(BaseModel):
    session_id: str
    user_prompt: str
    intent: str
    model_used: str
    tools_invoked: List[str]
    response_text: str
    data: Dict[str, Any] = Field(default_factory=dict)


class TicketConfirmRequest(BaseModel):
    approved: bool = Field(..., description="True to apply changes, False to reject")


class TTSRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize to speech")


# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------


@app.get("/api/status")
def get_system_status() -> Dict[str, Any]:
    """Retrieve live status of LLM models, file memory, RAG store, and sessions."""
    orch = get_orchestrator()
    reasoning_model = orch.registry.get_reasoning_model()
    coding_model = orch.registry.get_coding_model()

    is_ollama_alive = orch.ollama.is_alive()
    recent_files = orch.file_memory.get_recent_files(limit=100)
    rag_count = orch.vector_store.count()

    gpu_info = "N/A"
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            vram_alloc = torch.cuda.memory_allocated(0) / (1024**3)
            gpu_info = f"{name} ({vram_alloc:.1f}GB / {vram_total:.1f}GB VRAM)"
    except Exception:
        pass

    return {
        "status": "online",
        "system_name": "Samarth's AI",
        "creators": "Devill KK 😈😈assisted by Shashank Dev, and co-assisted by team Code Samarth.",
        "reasoning_model": reasoning_model,
        "coding_model": coding_model,
        "ollama_alive": is_ollama_alive,
        "gpu_info": gpu_info,
        "remembered_files_count": len(recent_files),
        "rag_indexed_chunks": rag_count,
        "base_directory": str(BASE_DIR),
    }


@app.get("/api/models")
def get_available_models() -> Dict[str, Any]:
    """List all locally available Ollama models."""
    orch = get_orchestrator()
    try:
        models = orch.ollama.list_models()
        return {"models": models, "count": len(models)}
    except Exception as e:
        return {"models": [], "count": 0, "error": str(e)}


@app.get("/api/tree")
def get_project_tree(path: Optional[str] = None, max_depth: int = 3) -> Dict[str, Any]:
    """Return both ASCII formatted directory tree and structured JSON hierarchical tree for given path."""
    orch = get_orchestrator()
    target_path = path.strip().strip("\"'") if path and path.strip() else "."
    ascii_tree = orch.file_manager.list_directory_tree(path=target_path, max_depth=max_depth)

    # Resolve root for json tree
    resolved_root = orch.file_manager._resolve_safe_path(target_path)
    if not resolved_root.exists() and target_path != ".":
        for p in BASE_DIR.rglob(f"*{target_path}*"):
            if not orch.file_manager.is_excluded_path(p):
                resolved_root = p
                break

    def build_node(dir_path: Path, current_depth: int) -> Dict[str, Any]:
        node: Dict[str, Any] = {
            "name": dir_path.name or str(dir_path),
            "path": str(dir_path.relative_to(BASE_DIR)) if dir_path.is_relative_to(BASE_DIR) and dir_path != BASE_DIR else str(dir_path),
            "type": "directory" if dir_path.is_dir() else "file",
            "children": [],
        }
        if not dir_path.is_dir() or current_depth >= max_depth:
            return node

        try:
            entries = sorted(list(dir_path.iterdir()), key=lambda e: (not e.is_dir(), e.name.lower()))
            for entry in entries:
                if orch.file_manager.is_excluded_path(entry):
                    continue
                if entry.is_dir():
                    node["children"].append(build_node(entry, current_depth + 1))
                else:
                    rel_p = str(entry.relative_to(BASE_DIR)) if entry.is_relative_to(BASE_DIR) else str(entry)
                    node["children"].append({
                        "name": entry.name,
                        "path": rel_p,
                        "type": "file",
                        "size": entry.stat().st_size,
                        "extension": entry.suffix.lower(),
                    })
        except Exception:
            pass
        return node

    json_tree = build_node(resolved_root if resolved_root.exists() else BASE_DIR, 0)
    return {
        "ascii_tree": ascii_tree,
        "json_tree": json_tree,
        "target_path": target_path,
        "base_directory": str(BASE_DIR),
    }


@app.get("/api/files")
def get_remembered_files(limit: int = 50, pattern: Optional[str] = None) -> Dict[str, Any]:
    """Retrieve remembered file locations tracked across sessions with optional pattern filter."""
    orch = get_orchestrator()
    files = orch.file_memory.get_recent_files(limit=limit)
    if pattern:
        pat = pattern.lower().strip()
        files = [f for f in files if pat in f.file_name.lower() or pat in f.file_path.lower() or (f.language and pat in f.language.lower())]
    return {
        "files": [f.model_dump() for f in files],
        "count": len(files),
    }


@app.get("/api/sessions")
def get_all_sessions(limit: int = 30) -> Dict[str, Any]:
    """Retrieve recent chat sessions from persistent SQLite storage."""
    orch = get_orchestrator()
    sessions = orch.chat_history.list_sessions(limit=limit)
    return {"sessions": [s.model_dump() for s in sessions]}


@app.post("/api/sessions/new")
def create_new_session(title: Optional[str] = None) -> Dict[str, Any]:
    """Create a new chat session."""
    orch = get_orchestrator()
    sid = orch.chat_history.create_session(title=title or "Web Session")
    return {"session_id": sid, "message": "Fresh session initialized, Sir."}


@app.get("/api/sessions/{session_id}/history")
def get_session_history(session_id: str, limit: int = 50) -> Dict[str, Any]:
    """Retrieve message history for a specific session."""
    orch = get_orchestrator()
    history = orch.chat_history.get_session_history(session_id, limit=limit)
    return {
        "session_id": session_id,
        "messages": [m.model_dump() for m in history],
    }


@app.post("/api/chat", response_model=ChatResponse)
def handle_chat_request(req: ChatRequest) -> ChatResponse:
    """Main conversational & command dispatch endpoint."""
    orch = get_orchestrator()
    sid = req.session_id or orch.chat_history.create_session("Web Session")
    prompt = req.prompt.strip()

    # Intercept specific UI commands
    p_lower = prompt.lower()

    if p_lower in ("/clear", "clear", "cls"):
        return ChatResponse(
            session_id=sid,
            user_prompt=prompt,
            intent="GENERAL",
            model_used="Samarth's AI",
            tools_invoked=["ClearScreen"],
            response_text="Sir, screen cleared.",
            data={"action": "clear"},
        )

    if p_lower.startswith("/models") or p_lower in ("models",):
        models = orch.ollama.list_models()
        coding_m = orch.registry.get_coding_model()
        reasoning_m = orch.registry.get_reasoning_model()
        model_list_str = "\n".join(f"- `{m}`" for m in models) if models else "No models detected."
        return ChatResponse(
            session_id=sid,
            user_prompt=prompt,
            intent="GENERAL",
            model_used="Samarth's AI",
            tools_invoked=["ModelRegistry"],
            response_text=(
                f"### Sovereign AI Workbench Model Roles\n\n"
                f"- 💻 **Autonomous Coding Engine**: `{coding_m}` (Qwen 2.5 Coder)\n"
                f"- 🧠 **General Reasoning Engine**: `{reasoning_m}`\n\n"
                f"**Locally Available Models on Host:**\n{model_list_str}"
            ),
            data={"models": models, "coding_model": coding_m, "reasoning_model": reasoning_m},
        )

    if p_lower.startswith("/status") or p_lower in ("status",):
        status_info = get_system_status()
        status_text = (
            f"### Samarth's AI System Status\n\n"
            f"- **Status**: Operational (100% Offline & Sovereign)\n"
            f"- **Autonomous Coding Engine**: `{status_info['coding_model']}` (Qwen 2.5 Coder)\n"
            f"- **General Reasoning Engine**: `{status_info['reasoning_model']}`\n"
            f"- **GPU Hardware**: {status_info['gpu_info']}\n"
            f"- **Remembered File Locations**: {status_info['remembered_files_count']}\n"
            f"- **RAG Ingested Chunks**: {status_info['rag_indexed_chunks']}\n"
            f"- **Active Session**: `{sid}`\n"
        )
        return ChatResponse(
            session_id=sid,
            user_prompt=prompt,
            intent="GENERAL",
            model_used="Samarth's AI",
            tools_invoked=["SystemStatus"],
            response_text=status_text,
            data=status_info,
        )

    if p_lower.startswith("/rag") or p_lower in ("rag",):
        parts = prompt.split(maxsplit=1)
        subcmd = parts[1].strip() if len(parts) > 1 else ""

        if subcmd.lower() in ("reset", "clear"):
            orch.vector_store.reset_collection()
            return ChatResponse(
                session_id=sid,
                user_prompt=prompt,
                intent="RAG_QUERY",
                model_used="Samarth's AI",
                tools_invoked=["VectorStore.reset_collection"],
                response_text="Sir, the local ChromaDB vector store collection has been completely reset. Total indexed chunks: 0.",
                data={"total_chunks": 0, "action": "reset"},
            )

        if not subcmd or subcmd.lower() in ("status", "info"):
            kb_count = orch.vector_store.count()
            status_text = (
                f"### Local RAG Knowledge Base (ChromaDB)\n\n"
                f"- **Vector Store**: ChromaDB (Local Persistent)\n"
                f"- **Embedding Model**: `{orch.vector_store.embedding_model}`\n"
                f"- **Total Indexed Chunks**: `{kb_count}`\n\n"
                f"> **Actions (Sir):**\n"
                f"> - Click the **RAG** button in the header bar to upload documents (PDF, Word, Excel, Markdown, Code, TXT).\n"
                f"> - Ask any question directly in chat (e.g. *\"According to the document, ...\"*) to query the knowledge base.\n"
                f"> - Type `/rag reset` to clear all indexed chunks."
            )
            return ChatResponse(
                session_id=sid,
                user_prompt=prompt,
                intent="RAG_QUERY",
                model_used="Samarth's AI",
                tools_invoked=["VectorStore"],
                response_text=status_text,
                data={"total_chunks": kb_count, "embedding_model": orch.vector_store.embedding_model},
            )

    # Standard processing through MasterOrchestrator
    try:
        resp = orch.process(prompt=prompt, session_id=sid)
        return ChatResponse(
            session_id=resp.session_id,
            user_prompt=resp.user_prompt,
            intent=resp.intent,
            model_used=resp.model_used,
            tools_invoked=resp.tools_invoked,
            response_text=resp.response_text,
            data=resp.data,
        )
    except Exception as e:
        logger.error("Error processing chat prompt: %s", e, exc_info=True)
        return ChatResponse(
            session_id=sid,
            user_prompt=prompt,
            intent="GENERAL",
            model_used="Samarth's AI",
            tools_invoked=["ErrorHandler"],
            response_text=f"Sir, an error occurred while processing your request: {e}",
            data={"error": str(e)},
        )


@app.post("/api/rag/upload")
async def upload_and_ingest_rag(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Ingest uploaded document (PDF, Word, Excel, text, or code) into local ChromaDB vector store."""
    orch = get_orchestrator()
    doc_extractor = get_extractor()

    # Save uploaded file to temp file
    suffix = Path(file.filename or "uploaded_file").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        ids = doc_extractor.ingest_into_vector_store(
            file_path=tmp_path,
            vector_store=orch.vector_store,
        )
        total_count = orch.vector_store.count()
        return {
            "success": True,
            "filename": file.filename,
            "chunks_ingested": len(ids),
            "total_knowledge_base_chunks": total_count,
            "message": f"Sir, successfully ingested '{file.filename}' ({len(ids)} chunks) into local ChromaDB.",
        }
    except Exception as e:
        logger.error("RAG upload failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass


@app.get("/api/rag/status")
def get_rag_status() -> Dict[str, Any]:
    """Retrieve RAG knowledge base statistics and list of indexed documents."""
    orch = get_orchestrator()
    count = orch.vector_store.count()
    sources = set()
    if count > 0:
        try:
            data = orch.vector_store._collection.get(include=["metadatas"])
            if data and data.get("metadatas"):
                for m in data["metadatas"]:
                    if m and m.get("source"):
                        sources.add(Path(m["source"]).name)
        except Exception:
            pass

    return {
        "total_chunks": count,
        "collection_name": orch.vector_store.collection_name,
        "embedding_model": orch.vector_store.embedding_model,
        "indexed_documents": sorted(list(sources)),
        "documents_count": len(sources),
    }


@app.post("/api/rag/reset")
def reset_rag_knowledge_base() -> Dict[str, Any]:
    """Clear all document chunks from the local ChromaDB vector store."""
    orch = get_orchestrator()
    orch.vector_store.reset_collection()
    return {
        "success": True,
        "total_chunks": 0,
        "message": "Sir, the local knowledge base has been completely reset.",
    }


@app.get("/api/tickets")
def get_pending_tickets() -> Dict[str, Any]:
    """List all pending file edit / creation tickets requiring human confirmation."""
    orch = get_orchestrator()
    tickets = [t.model_dump() for t in orch.file_manager.get_pending_tickets()]
    return {"tickets": tickets, "count": len(tickets)}


@app.post("/api/tickets/{ticket_id}/confirm")
def confirm_ticket(ticket_id: str, req: TicketConfirmRequest) -> Dict[str, Any]:
    """Approve or reject a pending file edit ticket."""
    orch = get_orchestrator()
    result = orch.file_manager.confirm_file_edit(ticket_id=ticket_id, approved=req.approved)
    return result


@app.post("/api/voice/listen")
def listen_microphone() -> Dict[str, Any]:
    """Trigger microphone recording with VAD and return transcribed text via faster-whisper."""
    v = get_voice()
    if not v:
        raise HTTPException(status_code=503, detail="Local Voice Interface is unavailable on this machine.")

    try:
        transcribed = v.listen_vad(max_wait_seconds=8.0, silence_duration=0.8)
        return {
            "success": bool(transcribed),
            "transcription": transcribed or "",
            "message": "Speech transcribed successfully, Sir." if transcribed else "No speech detected.",
        }
    except Exception as e:
        logger.error("Voice listen error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/voice/speak")
def speak_text(req: TTSRequest) -> Dict[str, Any]:
    """Speak text aloud using local TTS."""
    v = get_voice()
    if not v:
        return {"success": False, "message": "TTS engine unavailable."}

    def _speak_bg():
        try:
            v.speak(req.text)
        except Exception as e:
            logger.warning("TTS speech error: %s", e)

    threading.Thread(target=_speak_bg, daemon=True).start()
    return {"success": True, "message": "Speech synthesis started."}


# ---------------------------------------------------------
# Static Frontend Files Mount
# ---------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_frontend_index():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return JSONResponse({"status": "Frontend initialized, please create index.html"})
