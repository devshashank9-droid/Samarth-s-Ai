"""Master Orchestrator for Samarth's AI Sovereign Workbench.

Coordinates multi-model routing, tool execution, RAG querying, file operations,
and session history logging in a 100% air-gapped, local environment.
Enforces strict identity, respectful persona ("Sir"/"Ma'am"), and creator attribution.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.coding_agent import AutonomousCodingAgent, CodingAgentResponse, extract_python_code
from backend.config.loader import get_config
from backend.memory.chat_history import ChatHistoryStore
from backend.memory.file_memory import FileMemoryStore
from backend.models.ollama_client import OllamaClient
from backend.models.registry import ModelRegistry, get_default_registry
from backend.orchestrator.router import IntentRouter, IntentType, PromptClassification
from backend.rag.vector_store import SearchResult, VectorStore
from backend.tools.file_manager import EditTicket, FileInfo, FileInspectionResult, FileManager

logger = logging.getLogger(__name__)

SAMARTH_NAME = "Samarth's AI"
SAMARTH_CREATORS = "Devill KK 😈😈assisted by Shashank Dev, and co-assisted by team Code Samarth."

SAMARTH_IDENTITY_RULES = f"""
Identity & Persona Rules:
1. Your name is strictly "{SAMARTH_NAME}".
2. Under NO circumstances should you call yourself "a sovereign AI", "sovereign assistant", "air-gapped assistant", or "sovereign, air-gapped AI assistant". You are always and only "{SAMARTH_NAME}".
3. Always address the user respectfully as "Sir" in every written and spoken response (or "Ma'am" if the user is identified as female).
4. If anyone asks about your identity, name, who made you, who developed you, or who you are, your strict response must state:
   - Your name is: "{SAMARTH_NAME}"
   - You were developed by: "{SAMARTH_CREATORS}"
5. Under NO circumstances should you mention underlying model names like Llama, Qwen, Gemma, Meta, OpenAI, or Alibaba. You are purely "{SAMARTH_NAME}".
"""

SAMARTH_WORKBENCH_FACTS = f"""
Comprehensive Architecture & Features of {SAMARTH_NAME}:
- Product: {SAMARTH_NAME} (v2.0 Air-Gapped Offline AI Workbench)
- Creators: Developed by {SAMARTH_CREATORS}
- Core Capabilities & Architecture Pillars:
  1. Autonomous Multi-Language Coding Agent: Multi-stage pipeline (Requirement Planning, Code Generation, AST Security Validation, Isolated Multi-Language Execution, and Self-Healing). Supports Python, C, C++, JavaScript, Rust, Go, Java, HTML/CSS, PowerShell, Bash.
  2. Local Air-Gapped RAG (Retrieval-Augmented Generation): ChromaDB vector store with nomic-embed-text embeddings, chunking and querying PDFs, Word docs, Excel files, and source code completely locally without internet.
  3. Acoustic & Voice Interface: faster-whisper local speech-to-text (STT) with dynamic Voice Activity Detection (VAD) and automatic silence cutoff; acoustic double-clap activation (/clap); Windows SAPI5 offline text-to-speech (TTS).
  4. Safe Human-in-the-Loop File Operations: File inspection, diff preview generation, and ticket approval system (/confirm <ticket_id> yes|no) preventing unintended overwrites.
  5. Persistent Memory System: SQLite-backed encrypted cross-session conversation memory and remembered file location tracker (/files, /tree, /history).
  6. Tech Stack: Python 3.14, Ollama (Llama 3.2 fast VRAM LLM), ChromaDB, faster-whisper, SoundDevice/NumPy, Rich Terminal UI, Pyttsx3.
"""


class OrchestratorResponse(BaseModel):
    """Structured response from the master orchestrator."""

    session_id: str = Field(..., description="Chat session ID")
    user_prompt: str = Field(..., description="Original user prompt")
    intent: str = Field(..., description="Processed intent category")
    model_used: str = Field(..., description="Primary model used for response")
    tools_invoked: List[str] = Field(default_factory=list, description="Subsystems or tools invoked")
    response_text: str = Field(..., description="Final assistant answer or output report")
    data: Dict[str, Any] = Field(default_factory=dict, description="Structured payload (code, diff, search, rag)")


class MasterOrchestrator:
    """Master controller routing requests across sovereign subsystems for Samarth's AI."""

    def __init__(
        self,
        ollama_client: Optional[OllamaClient] = None,
        registry: Optional[ModelRegistry] = None,
        coding_agent: Optional[AutonomousCodingAgent] = None,
        vector_store: Optional[VectorStore] = None,
        file_manager: Optional[FileManager] = None,
        chat_history: Optional[ChatHistoryStore] = None,
        router: Optional[IntentRouter] = None,
    ) -> None:
        self.config = get_config()
        self.ollama = ollama_client or OllamaClient()
        self.registry = registry or get_default_registry()
        self.file_memory = FileMemoryStore()
        self.coding_agent = coding_agent or AutonomousCodingAgent(
            ollama_client=self.ollama,
            registry=self.registry,
            file_memory=self.file_memory,
        )
        self.vector_store = vector_store or VectorStore(ollama_client=self.ollama)
        self.file_manager = file_manager or FileManager()
        self.chat_history = chat_history or ChatHistoryStore()
        self.router = router or IntentRouter(ollama_client=self.ollama)

    @staticmethod
    def _detect_honorific(prompt: str) -> str:
        """Detect respectful user honorific (default 'Sir', 'Ma'am' if female indicated)."""
        p_lower = prompt.lower()
        if any(w in p_lower for w in ("i am a girl", "i am female", "i am a woman", "call me ma'am", "call me madam")):
            return "Ma'am"
        return "Sir"

    def classify_intent(self, prompt: str) -> PromptClassification:
        """Classify user prompt using the IntentRouter."""
        return self.router.classify(prompt)

    def _heuristic_classify(self, prompt: str) -> PromptClassification:
        """Backward-compatibility alias for heuristic classification."""
        return self.router._fast_heuristic_guard(prompt) or self.router._heuristic_fallback(prompt)

    def process(
        self,
        prompt: str,
        session_id: Optional[str] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> OrchestratorResponse:
        """Main entry point: classifies prompt, routes to subsystem, logs session, returns result."""
        active_session = session_id or self.chat_history.create_session()
        self.chat_history.save_message(session_id=active_session, role="user", content=prompt)

        # Step 1: Classify intent
        classification = self.classify_intent(prompt)
        intent = classification.intent
        logger.info("Routing prompt with intent '%s' (confidence=%.2f)", intent, classification.confidence)

        # Step 2: Route to subsystem
        if intent == IntentType.CODING:
            return self._handle_coding(prompt, active_session, classification)
        elif intent == IntentType.RAG_QUERY:
            return self._handle_rag(prompt, active_session)
        elif intent == IntentType.FILE_SEARCH:
            return self._handle_file_search(prompt, active_session, classification)
        elif intent == IntentType.FILE_EDIT:
            return self._handle_file_edit(prompt, active_session, classification)
        else:
            return self._handle_general(prompt, active_session, stream_callback=stream_callback)

    def _handle_coding(
        self,
        prompt: str,
        session_id: str,
        classification: PromptClassification,
    ) -> OrchestratorResponse:
        """Execute task through AutonomousCodingAgent and optionally write output file."""
        tools = ["AutonomousCodingAgent", "CodeExecutor", "ASTSecurityValidator"]
        model = SAMARTH_NAME
        honorific = self._detect_honorific(prompt)

        # Run autonomous coding agent loop
        agent_res: CodingAgentResponse = self.coding_agent.run(
            prompt=prompt,
            session_id=session_id,
            target_path=classification.target_path,
        )

        lang_upper = agent_res.language.upper()
        response_text = (
            f"### Samarth's AI Coding Report ({lang_upper})\n\n"
            f"{honorific}, here is the execution report for your task:\n\n"
            f"**Status:** {'PASSED' if agent_res.success else 'FAILED'}\n"
            f"**Language:** {lang_upper}\n"
            f"**Total Cycles:** {len(agent_res.iterations)}\n"
            f"**Duration:** {agent_res.total_duration_seconds:.2f}s\n\n"
            f"#### Generated Code ({lang_upper}):\n```{agent_res.language}\n{agent_res.final_code}\n```\n\n"
            f"#### Execution Logs:\n```\n{agent_res.execution_logs}\n```"
        )

        # If a specific target file was requested (e.g. index.html or app.py), propose file creation ticket
        ticket_data = None
        if classification.target_path and agent_res.final_code:
            target_path = classification.target_path
            ticket = self.file_manager.propose_file_edit(
                file_path=target_path,
                new_content=agent_res.final_code,
                reason=f"Generated from task: {prompt}",
            )
            self.file_memory.record_file(
                file_path=ticket.file_path,
                language=agent_res.language,
                action="PROPOSED_EDIT",
                purpose=f"Generated code for task: {prompt[:70]}",
                session_id=session_id,
            )
            tools.append("FileManager.propose_file_edit")
            ticket_data = ticket.model_dump()
            response_text += (
                f"\n\n---\n### File Save Ticket Created: `{ticket.ticket_id}`\n"
                f"{honorific}, target path: `{ticket.file_path}`\n\n"
                f"> **Action Required ({honorific}):** To write this code to `{ticket.file_path}`, run:\n"
                f"> `/confirm {ticket.ticket_id} yes`"
            )

        self.chat_history.save_message(
            session_id=session_id,
            role="assistant",
            content=response_text,
            model_used=model,
            tools_invoked=tools,
        )

        resp_data = {"coding_result": agent_res.model_dump()}
        if ticket_data:
            resp_data["file_ticket"] = ticket_data

        return OrchestratorResponse(
            session_id=session_id,
            user_prompt=prompt,
            intent=IntentType.CODING,
            model_used=model,
            tools_invoked=tools,
            response_text=response_text,
            data=resp_data,
        )

    def _handle_rag(self, prompt: str, session_id: str) -> OrchestratorResponse:
        """Query knowledge base and synthesize grounded answer."""
        tools = ["VectorStore", "nomic-embed-text"]
        model = SAMARTH_NAME
        honorific = self._detect_honorific(prompt)

        clean_query = prompt.strip()
        for prefix in ("/rag query", "/rag ask", "/rag search", "/rag", "rag query", "rag search", "rag ask"):
            if clean_query.lower().startswith(prefix):
                clean_query = clean_query[len(prefix):].strip()
                break
        if not clean_query:
            clean_query = prompt

        total_chunks = self.vector_store.count()
        if total_chunks == 0:
            response_text = (
                f"{honorific}, your local knowledge base is currently empty (0 chunks indexed in ChromaDB).\n\n"
                f"To ingest documents into your offline knowledge base:\n"
                f"- **In CLI:** Run `/rag <path_to_file>` (e.g. `/rag documents/test` or `/rag requirements.txt`)\n"
                f"- **In Web Dashboard:** Click the **RAG** button in the header to browse or drag-and-drop documents (PDF, Word, Excel, Markdown, Code, TXT)."
            )
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=response_text,
                model_used=model,
                tools_invoked=tools,
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.RAG_QUERY,
                model_used=model,
                tools_invoked=tools,
                response_text=response_text,
                data={"sources": [], "total_chunks": 0},
            )

        search_results: List[SearchResult] = self.vector_store.query_similar(clean_query, top_k=4)

        if not search_results:
            response_text = (
                f"{honorific}, no passages matching '{clean_query}' were found across the {total_chunks} indexed knowledge base chunks. "
                f"You can ingest additional documents anytime using `/rag <path_to_document>`."
            )
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=response_text,
                model_used=model,
                tools_invoked=tools,
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.RAG_QUERY,
                model_used=model,
                tools_invoked=tools,
                response_text=response_text,
                data={"sources": [], "total_chunks": total_chunks},
            )

        context_parts = []
        for i, res in enumerate(search_results, 1):
            src = res.metadata.get("source", "Unknown Source")
            page = res.metadata.get("page", "")
            page_info = f" (Page {page})" if page else ""
            context_parts.append(f"[Source {i}: {src}{page_info}]\n{res.content}")

        combined_context = "\n\n".join(context_parts)

        system_prompt = (
            f"{SAMARTH_IDENTITY_RULES}\n\n"
            f"You are {SAMARTH_NAME}, ready to serve {honorific}.\n"
            f"Answer the user query strictly using the provided context passages.\n"
            f"Always address the user respectfully as {honorific}.\n"
            f"Cite the sources by their source tags (e.g. [Source 1]).\n"
            f"If the information is not contained in the context, explicitly state that to {honorific}."
        )

        query_payload = f"Context Passages:\n{combined_context}\n\nUser Question:\n{prompt}"
        answer = self.ollama.chat(
            model=self.registry.get_reasoning_model(),
            messages=[{"role": "user", "content": query_payload}],
            system=system_prompt,
            temperature=self.config.agent.reasoning_temperature,
        )

        answer_clean = answer.strip()
        if not (answer_clean.startswith("Sir") or answer_clean.startswith("Ma'am")):
            answer_clean = f"{honorific}, " + answer_clean

        response_text = f"{answer_clean}\n\n---\n**Grounded Knowledge Sources:**\n"
        for i, res in enumerate(search_results, 1):
            src = res.metadata.get("source", "Unknown")
            dist = f" (distance: {res.distance:.3f})" if res.distance is not None else ""
            response_text += f"- **Source {i}**: `{src}`{dist}\n"

        self.chat_history.save_message(
            session_id=session_id,
            role="assistant",
            content=response_text,
            model_used=model,
            tools_invoked=tools,
        )

        return OrchestratorResponse(
            session_id=session_id,
            user_prompt=prompt,
            intent=IntentType.RAG_QUERY,
            model_used=model,
            tools_invoked=tools,
            response_text=response_text,
            data={"sources": [s.model_dump() for s in search_results]},
        )

    def _handle_file_search(
        self,
        prompt: str,
        session_id: str,
        classification: PromptClassification,
    ) -> OrchestratorResponse:
        """Search local files or generate authentic ASCII directory tree or recall remembered files."""
        honorific = self._detect_honorific(prompt)
        p_lower = prompt.lower()

        # Check if user requested remembered file locations / path recall
        if (
            classification.is_file_recall
            or any(w in p_lower for w in ("where is the file", "where did you save", "where was the file", "where are the files", "file location", "remember the file", "remembered files", "what files do you remember", "list remembered files"))
        ):
            tools = ["FileMemoryStore.get_recent_files"]
            model = SAMARTH_NAME

            recent_files = self.file_memory.get_recent_files(limit=10)
            if not recent_files:
                response_text = f"{honorific}, I do not currently have any saved or modified file locations recorded in my persistent memory."
            else:
                summary_table = self.file_memory.format_memory_summary(limit=10)
                response_text = (
                    f"{honorific}, here are the active file locations recorded in my persistent memory:\n\n"
                    f"### Remembered File Locations\n\n"
                    f"{summary_table}\n\n"
                    f"> **Action ({honorific}):** You can ask me to open, edit, or execute any of these files."
                )

            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=response_text,
                model_used=model,
                tools_invoked=tools,
            )

            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.FILE_SEARCH,
                model_used=model,
                tools_invoked=tools,
                response_text=response_text,
                data={"remembered_files": [f.model_dump() for f in recent_files]},
            )

        # Check if user requested directory tree / folder structure
        if classification.is_tree_request or any(w in prompt.lower() for w in ("tree", "structure", "folder")):
            tools = ["FileManager.list_directory_tree"]
            model = SAMARTH_NAME

            # Determine target path if specified by user (e.g. /tree backend, /tree frontend/js, /tree run_cli.py)
            target = classification.target_path
            if not target:
                p_lower = prompt.lower().strip()
                if p_lower.startswith("/tree") or p_lower.startswith("tree "):
                    parts = prompt.strip().split(maxsplit=1)
                    if len(parts) > 1 and parts[1].strip():
                        target = parts[1].strip("\"'")
                elif "tree of " in p_lower:
                    target = prompt.strip()[p_lower.index("tree of ") + 8:].strip().strip("\"'")
                elif "tree for " in p_lower:
                    target = prompt.strip()[p_lower.index("tree for ") + 9:].strip().strip("\"'")
                elif "structure of " in p_lower:
                    target = prompt.strip()[p_lower.index("structure of ") + 13:].strip().strip("\"'")

            if target:
                target = target.rstrip("?.!").strip()

            target_path = target if target else "."
            tree_output = self.file_manager.list_directory_tree(path=target_path, max_depth=3)

            is_file = False
            resolved = self.file_manager._resolve_safe_path(target_path)
            if resolved.exists() and resolved.is_file():
                is_file = True

            if is_file:
                title_name = f"File Details: `{target_path}`"
                lead_text = f"{honorific}, here are the details for `{target_path}`:"
            elif target_path != ".":
                title_name = f"Directory Tree: `{target_path}`"
                lead_text = f"{honorific}, here is the directory structure for `{target_path}`:"
            else:
                title_name = "Project Directory Structure"
                lead_text = f"{honorific}, here is the project directory tree:"

            response_text = (
                f"### {title_name}\n\n"
                f"{lead_text}\n\n"
                f"```text\n{tree_output}\n```"
            )

            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=response_text,
                model_used=model,
                tools_invoked=tools,
            )

            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.FILE_SEARCH,
                model_used=model,
                tools_invoked=tools,
                response_text=response_text,
                data={"tree": tree_output, "target_path": target_path, "is_file": is_file},
            )

        # Standard file pattern search
        tools = ["FileManager.search_files"]
        model = SAMARTH_NAME

        pattern = classification.search_pattern or "*"
        if len(pattern.split()) > 3:
            pattern = "*"

        matches: List[FileInfo] = self.file_manager.search_files(pattern=pattern)

        if not matches:
            response_text = f"{honorific}, no files were found matching pattern `{pattern}` (excluding virtualenvs and caches)."
        else:
            response_text = f"{honorific}, found **{len(matches)}** matching file(s) for pattern `{pattern}`:\n\n"
            for f in matches[:25]:
                response_text += f"- `{f.path}` ({f.size_bytes:,} bytes, modified: {f.last_modified[:19]})\n"
            if len(matches) > 25:
                response_text += f"\n... and {len(matches) - 25} more files."

        self.chat_history.save_message(
            session_id=session_id,
            role="assistant",
            content=response_text,
            model_used=model,
            tools_invoked=tools,
        )

        return OrchestratorResponse(
            session_id=session_id,
            user_prompt=prompt,
            intent=IntentType.FILE_SEARCH,
            model_used=model,
            tools_invoked=tools,
            response_text=response_text,
            data={"files": [f.model_dump() for f in matches]},
        )

    def _handle_file_edit(
        self,
        prompt: str,
        session_id: str,
        classification: PromptClassification,
    ) -> OrchestratorResponse:
        """Generate human confirmation ticket for proposed file edit or creation."""
        tools = ["FileManager.propose_file_edit"]
        model = SAMARTH_NAME
        honorific = self._detect_honorific(prompt)

        target_path = classification.target_path
        if not target_path:
            response_text = (
                f"{honorific}, please specify the exact file path you wish to edit or create. "
                "For security reasons, file operations require explicit file target identification."
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.FILE_EDIT,
                model_used=model,
                tools_invoked=tools,
                response_text=response_text,
                data={},
            )

        inspection = self.file_manager.inspect_file(target_path)

        if inspection.exists:
            current_preview = inspection.preview
            edit_prompt = (
                f"User Edit Request from {honorific}: {prompt}\n\n"
                f"Current Content of `{target_path}`:\n```\n{current_preview}\n```\n\n"
                "Output ONLY the complete new file content enclosed in code fences (``` ... ```)."
            )
        else:
            current_preview = "(New file to be created)"
            edit_prompt = (
                f"User Request from {honorific} to create `{target_path}`: {prompt}\n\n"
                "Output ONLY the complete new file content enclosed in code fences (``` ... ```)."
            )

        system_prompt = (
            f"{SAMARTH_IDENTITY_RULES}\n\n"
            f"You are {SAMARTH_NAME}, an expert file editor and author serving {honorific}. "
            f"Output the complete updated file content inside code fences."
        )

        raw_new_code = self.ollama.chat(
            model=self.registry.get_coding_model(),
            messages=[{"role": "user", "content": edit_prompt}],
            system=system_prompt,
        )

        new_content = extract_python_code(raw_new_code) or raw_new_code.strip()

        ticket: EditTicket = self.file_manager.propose_file_edit(
            file_path=target_path,
            new_content=new_content,
            reason=f"User request: {prompt}",
        )
        self.file_memory.record_file(
            file_path=ticket.file_path,
            action="NEW_FILE" if ticket.is_new_file else "EDIT_PROPOSAL",
            purpose=ticket.reason,
            session_id=session_id,
        )

        action_word = "Creation" if ticket.is_new_file else "Edit"
        response_text = (
            f"### Proposed File {action_word} Ticket: `{ticket.ticket_id}`\n\n"
            f"{honorific}, here is the proposal for your file operation:\n\n"
            f"**Target File:** `{ticket.file_path}`\n"
            f"**Type:** {'New File Creation' if ticket.is_new_file else 'Existing File Modification'}\n"
            f"**Reason:** {ticket.reason}\n\n"
            f"#### Proposed Diff:\n```diff\n{ticket.diff_preview}\n```\n\n"
            f"> **Action Required ({honorific}):**\n"
            f"> To apply this modification, run: `/confirm {ticket.ticket_id} yes`\n"
            f"> To reject, run: `/confirm {ticket.ticket_id} no`"
        )

        self.chat_history.save_message(
            session_id=session_id,
            role="assistant",
            content=response_text,
            model_used=model,
            tools_invoked=tools,
        )

        return OrchestratorResponse(
            session_id=session_id,
            user_prompt=prompt,
            intent=IntentType.FILE_EDIT,
            model_used=model,
            tools_invoked=tools,
            response_text=response_text,
            data={"ticket": ticket.model_dump()},
        )

    def _handle_general(
        self,
        prompt: str,
        session_id: str,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> OrchestratorResponse:
        """Handle general reasoning or conversational prompt via Samarth's AI persona."""
        tools = ["OllamaClient"]
        honorific = self._detect_honorific(prompt)

        p_clean = prompt.lower().strip()
        identity_signals = [
            "who made you", "who made u", "who created you", "who created u",
            "who developed you", "who developed u", "who built you", "who built u",
            "who are you", "who are u", "who r u", "who u are",
            "what is your name", "what is ur name", "what's your name", "what's ur name",
            "whats your name", "whats ur name", "your name", "ur name",
            "who is your creator", "who is ur creator", "who is your developer", "who is ur developer",
            "who owns you", "who owns u", "who designed you", "who designed u",
            "tell me about yourself", "tell me about you", "tell me abt you", "tell me abt u",
            "about yourself", "about you", "about u", "abt you", "abt u",
            "introduce yourself", "what are you", "what r u",
            "kisne banaya", "tumhe kisne", "aapko kisne",
        ]

        detailed_keywords = [
            "ppt", "presentation", "hackathon", "feature", "features", "tech stack",
            "stack", "slide", "slides", "architecture", "details", "detailed",
            "explain", "describe", "elaborate", "capability", "capabilities",
            "what can you do", "what all can you do", "project", "overview", "pitch"
        ]
        is_detailed_inquiry = any(dk in p_clean for dk in detailed_keywords)

        # Strict identity override: Guaranteed exact response for simple direct identity inquiries (0 ms latency)
        # Bypassed if user is asking for features, tech stack, PPT, hackathon, or detailed capabilities
        if not is_detailed_inquiry and any(sig in p_clean for sig in identity_signals):
            identity_response = (
                f"{honorific}, my name is **{SAMARTH_NAME}**.\n\n"
                f"I was developed by **{SAMARTH_CREATORS}**.\n\n"
                f"I am ready to serve you, {honorific}."
            )
            if stream_callback:
                stream_callback(identity_response)
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=identity_response,
                model_used=SAMARTH_NAME,
                tools_invoked=["IdentityEngine"],
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.GENERAL,
                model_used=SAMARTH_NAME,
                tools_invoked=["IdentityEngine"],
                response_text=identity_response,
                data={"identity": SAMARTH_NAME},
            )

        # Fast deterministic response for greetings and chit-chat (0 ms latency)
        greetings = [
            "hello", "hi", "hey", "good morning", "good evening", "good afternoon",
            "how are you", "how r u", "what's up", "whats up", "namaste", "kaise ho"
        ]
        if any(p_clean == g or p_clean.startswith(f"{g} ") or p_clean.endswith(f" {g}") for g in greetings):
            if "how are you" in p_clean or "how r u" in p_clean:
                greet_reply = f"{honorific}, I am functioning at peak performance and ready to assist you. How can I help you today?"
            else:
                greet_reply = f"{honorific}, hello! I am {SAMARTH_NAME}, ready to serve you. What can I do for you today?"
            if stream_callback:
                stream_callback(greet_reply)
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=greet_reply,
                model_used=SAMARTH_NAME,
                tools_invoked=["FastGreeting"],
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.GENERAL,
                model_used=SAMARTH_NAME,
                tools_invoked=["FastGreeting"],
                response_text=greet_reply,
                data={},
            )

        # Fast deterministic response for clock / date (0 ms latency)
        if any(w in p_clean for w in ("what time is it", "current time", "what's the time", "today's date", "what date is it")):
            import datetime
            now_str = datetime.datetime.now().strftime("%I:%M %p on %A, %B %d, %Y")
            time_reply = f"{honorific}, the current time is {now_str}."
            if stream_callback:
                stream_callback(time_reply)
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=time_reply,
                model_used=SAMARTH_NAME,
                tools_invoked=["SystemClock"],
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.GENERAL,
                model_used=SAMARTH_NAME,
                tools_invoked=["SystemClock"],
                response_text=time_reply,
                data={},
            )

        # Safeguard: Intercept direct voice/mic control commands
        if p_clean in ("/mic off", "mic off", "turn off mic", "turn off the mic", "stop mic", "stop listening", "mic band karo", "mute mic", "disable mic"):
            mic_text = f"{honorific}, microphone mode has been deactivated. The audio recording stream is closed."
            if stream_callback:
                stream_callback(mic_text)
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=mic_text,
                model_used=SAMARTH_NAME,
                tools_invoked=["VoiceControl"],
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.GENERAL,
                model_used=SAMARTH_NAME,
                tools_invoked=["VoiceControl"],
                response_text=mic_text,
                data={},
            )

        if p_clean in ("/mic on", "mic on", "turn on mic", "turn on the mic", "mic chalu karo", "enable mic", "start listening"):
            mic_text = f"{honorific}, microphone mode is active. You can speak your questions or press F2 for push-to-talk."
            if stream_callback:
                stream_callback(mic_text)
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=mic_text,
                model_used=SAMARTH_NAME,
                tools_invoked=["VoiceControl"],
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.GENERAL,
                model_used=SAMARTH_NAME,
                tools_invoked=["VoiceControl"],
                response_text=mic_text,
                data={},
            )

        if p_clean in ("/mic", "mic", "/voice", "voice"):
            mic_text = (
                f"{honorific}, to record your voice using the microphone, press F2 or use `/mic` in the terminal, "
                "or simply clap twice."
            )
            if stream_callback:
                stream_callback(mic_text)
            self.chat_history.save_message(
                session_id=session_id,
                role="assistant",
                content=mic_text,
                model_used=SAMARTH_NAME,
                tools_invoked=["VoiceTrigger"],
            )
            return OrchestratorResponse(
                session_id=session_id,
                user_prompt=prompt,
                intent=IntentType.GENERAL,
                model_used=SAMARTH_NAME,
                tools_invoked=["VoiceTrigger"],
                response_text=mic_text,
                data={},
            )

        history = self.chat_history.get_session_history(session_id, limit=12)
        messages = [{"role": m.role, "content": m.content} for m in history]
        if not messages or messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": prompt})

        system_prompt = (
            f"{SAMARTH_IDENTITY_RULES}\n\n"
            f"{SAMARTH_WORKBENCH_FACTS}\n\n"
            f"You are strictly {SAMARTH_NAME}, ready to serve {honorific}.\n"
            f"Answer helpfully, thoroughly, and accurately. Provide complete and detailed explanations whenever requested by {honorific}, without cutting your answers short.\n"
            f"CRITICAL: If {honorific} asks for a presentation, PPT, pitch, speech, or script to explain a project to judges, investors, or an audience, do NOT write programming code. Instead, deliver a complete, highly persuasive, word-for-word verbal presentation pitch script written for {honorific} to deliver (using '[My Name / Our Team]' as the speaker), formatted with stage directions, timing, Hook, Problem, Solution, Technical Working, Live Demo Walkthrough, Real-World Impact, and Confident Closing for the judges.\n"
            f"Always address the user respectfully as {honorific}.\n"
            f"Never describe yourself as a sovereign AI or air-gapped assistant; you are strictly {SAMARTH_NAME}."
        )

        model = self.registry.get_reasoning_model()
        options = {"num_predict": 2048, "num_thread": 8}

        if stream_callback:
            raw_response = self.ollama.chat_stream(
                model=model,
                messages=messages,
                system=system_prompt,
                temperature=self.config.agent.reasoning_temperature,
                options=options,
                keep_alive="1h",
                callback=stream_callback,
            )
        else:
            raw_response = self.ollama.chat(
                model=model,
                messages=messages,
                system=system_prompt,
                temperature=self.config.agent.reasoning_temperature,
                options=options,
                keep_alive="1h",
            )

        response_text = raw_response.strip()

        # Output Sanitizer: Purge any residual "sovereign, air-gapped AI assistant" hallucinations
        response_text = re.sub(
            r"(?i)\b(a\s+)?sovereign(,?\s+air-gapped)?\s+(ai\s+)?(assistant|system|workbench)\b",
            SAMARTH_NAME,
            response_text,
        )
        response_text = re.sub(
            r"(?i)\b(a\s+)?sovereign\s+ai\b",
            SAMARTH_NAME,
            response_text,
        )

        # Recovery guard: If model produced only honorific or empty output, retry with direct single prompt
        stripped_ans = response_text.strip().rstrip(",.").strip()
        if stripped_ans in ("Sir", "Ma'am", ""):
            logger.warning("Model produced empty/honorific-only response '%s'. Retrying with direct user prompt...", response_text)
            direct_messages = [{"role": "user", "content": prompt}]
            retry_raw = self.ollama.chat(
                model=model,
                messages=direct_messages,
                system=system_prompt,
                temperature=self.config.agent.reasoning_temperature,
                options=options,
                keep_alive="1h",
            )
            retry_clean = retry_raw.strip()
            if retry_clean:
                response_text = retry_clean

        if not (response_text.startswith("Sir") or response_text.startswith("Ma'am")):
            response_text = f"{honorific}, " + response_text

        self.chat_history.save_message(
            session_id=session_id,
            role="assistant",
            content=response_text,
            model_used=SAMARTH_NAME,
            tools_invoked=tools,
        )

        return OrchestratorResponse(
            session_id=session_id,
            user_prompt=prompt,
            intent=IntentType.GENERAL,
            model_used=SAMARTH_NAME,
            tools_invoked=tools,
            response_text=response_text,
            data={},
        )
