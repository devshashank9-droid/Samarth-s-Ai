"""Intent Classification & Routing Subsystem for Sovereign AI Workbench.

Classifies incoming user prompts into 5 distinct operational intents:
1. CODING: Generating, writing, or debugging code, scripts, HTML/JS, or programs.
2. FILE_SEARCH: Listing directories, generating ASCII trees, or searching local files.
3. FILE_EDIT: Modifying, patching, or rewriting existing project files.
4. RAG_QUERY: Answering questions strictly from local ingested documents/manuals.
5. GENERAL: World facts, trivia, concepts, definitions, and conversational reasoning.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.config.loader import get_config
from backend.models.ollama_client import OllamaClient

logger = logging.getLogger(__name__)


class IntentType:
    CODING = "CODING"
    RAG_QUERY = "RAG_QUERY"
    FILE_SEARCH = "FILE_SEARCH"
    FILE_EDIT = "FILE_EDIT"
    GENERAL = "GENERAL"


class PromptClassification(BaseModel):
    """Result of user prompt classification."""

    intent: str = Field(..., description="Classified intent (CODING, RAG_QUERY, FILE_SEARCH, FILE_EDIT, GENERAL)")
    confidence: float = Field(default=1.0, description="Classification confidence (0.0 - 1.0)")
    explanation: str = Field(default="", description="Reasoning behind classification")
    target_path: Optional[str] = Field(default=None, description="Target file path if applicable")
    search_pattern: Optional[str] = Field(default=None, description="Search pattern or directory if applicable")
    is_tree_request: bool = Field(default=False, description="True if prompt requests directory tree structure")
    is_file_recall: bool = Field(default=False, description="True if prompt requests remembered file locations")


class IntentRouter:
    """Classifies user intent and routes across sovereign workbench subsystems."""

    def __init__(self, ollama_client: Optional[OllamaClient] = None) -> None:
        self.config = get_config()
        self.ollama = ollama_client or OllamaClient()

    def classify(self, prompt: str) -> PromptClassification:
        """Classify user prompt using ultra-fast deterministic heuristic router (0 ms latency)."""
        # 1. Check strong deterministic heuristic guards first
        fast_match = self._fast_heuristic_guard(prompt)
        if fast_match:
            logger.debug("Fast heuristic rule matched: %s", fast_match.intent)
            return fast_match

        # 2. Check comprehensive rule-based fallback (0 ms)
        fallback_match = self._heuristic_fallback(prompt)
        if fallback_match and fallback_match.intent != IntentType.GENERAL:
            return fallback_match

        # 3. Default to GENERAL instantly without burning 20s in LLM routing
        return PromptClassification(
            intent=IntentType.GENERAL,
            confidence=0.95,
            explanation="Ultra-fast deterministic classification for general reasoning.",
        )

    def _fast_heuristic_guard(self, prompt: str) -> Optional[PromptClassification]:
        """Apply fast, high-confidence deterministic patterns to eliminate misclassifications."""
        p_clean = prompt.strip().lower()

        # Check for identity, creator, and origin questions
        identity_keywords = [
            "who made you",
            "who made u",
            "who created you",
            "who created u",
            "who developed you",
            "who developed u",
            "who built you",
            "who built u",
            "who are you",
            "who are u",
            "who r u",
            "who u are",
            "what is your name",
            "what is ur name",
            "what's your name",
            "what's ur name",
            "whats your name",
            "whats ur name",
            "who is your creator",
            "who is ur creator",
            "who is your developer",
            "who is ur developer",
            "who owns you",
            "who owns u",
            "who designed you",
            "who designed u",
            "tell me about yourself",
            "tell me about you",
            "tell me abt you",
            "tell me abt u",
            "about yourself",
            "about you",
            "about u",
            "abt you",
            "abt u",
            "introduce yourself",
            "introduce u",
            "what are you",
            "what r u",
            "kisne banaya",
            "tumhe kisne",
            "aapko kisne",
        ]
        if any(ik in p_clean for ik in identity_keywords):
            return PromptClassification(
                intent=IntentType.GENERAL,
                confidence=1.0,
                explanation="Identity and creator inquiry for Samarth's AI.",
            )

        # Check for directory tree / structure requests
        tree_keywords = [
            "/tree",
            "tree",
            "folder structure",
            "directory tree",
            "project structure",
            "show tree",
            "list tree",
            "show folders",
            "project tree",
            "file tree",
            "tree structure",
        ]
        if any(p_clean == tk or p_clean.startswith(f"{tk} ") or tk in p_clean for tk in tree_keywords):
            target_p = None
            if p_clean.startswith("/tree") or p_clean.startswith("tree "):
                parts = prompt.strip().split(maxsplit=1)
                if len(parts) > 1 and parts[1].strip():
                    target_p = parts[1].strip("\"'")
            elif "tree of " in p_clean:
                target_p = prompt.strip()[p_clean.index("tree of ") + 8:].strip().strip("\"'")
            elif "tree for " in p_clean:
                target_p = prompt.strip()[p_clean.index("tree for ") + 9:].strip().strip("\"'")
            elif "structure of " in p_clean:
                target_p = prompt.strip()[p_clean.index("structure of ") + 13:].strip().strip("\"'")

            if target_p:
                target_p = target_p.rstrip("?.!").strip()

            return PromptClassification(
                intent=IntentType.FILE_SEARCH,
                confidence=1.0,
                explanation="Detected explicit request for directory tree structure.",
                is_tree_request=True,
                target_path=target_p,
            )

        # Check for explicit RAG / Knowledge Base / Document queries
        rag_keywords = [
            "/rag",
            "rag query",
            "rag search",
            "rag ask",
            "query rag",
            "ask rag",
            "search rag",
            "in the document",
            "in the documents",
            "from the document",
            "from the documents",
            "from the pdf",
            "from the doc",
            "according to the document",
            "according to the manual",
            "according to the policy",
            "in the knowledge base",
            "search the knowledge base",
            "query knowledge base",
            "what does the document say",
            "what do the documents say",
            "what does the manual say",
            "what is in the document",
            "search in documents",
            "search documents",
        ]
        if any(p_clean == rk or p_clean.startswith(f"{rk} ") or rk in p_clean for rk in rag_keywords):
            return PromptClassification(
                intent=IntentType.RAG_QUERY,
                confidence=1.0,
                explanation="Detected explicit RAG or document knowledge base query.",
            )

        # Check for remembered file locations / path recall
        file_recall_keywords = [
            "/files",
            "files",
            "/remembered",
            "remembered",
            "where is the file",
            "where are the files",
            "where is my file",
            "where did you save",
            "where was the file saved",
            "where is it saved",
            "file location",
            "remember the file",
            "remember file",
            "remembered files",
            "what files do you remember",
            "which files do you remember",
            "list remembered files",
            "show saved files",
            "show remembered files",
        ]
        if any(fk in p_clean for fk in file_recall_keywords):
            return PromptClassification(
                intent=IntentType.FILE_SEARCH,
                confidence=1.0,
                explanation="Inquiry asking to recall remembered file location(s).",
                is_file_recall=True,
            )

        # Check for general world knowledge questions (singers, actors, capitals, concepts)
        general_starters = [
            "who is the singer",
            "who sang",
            "who is ",
            "who was ",
            "who wrote ",
            "what is the capital",
            "what is the meaning of",
            "tell me about ",
            "why does ",
            "how does the sun",
            "explain the concept of",
        ]
        rag_signals = ["document", "manual", "sop", "policy", "pdf", "docx", "rag", "knowledge base"]
        has_rag_signal = any(rs in p_clean for rs in rag_signals)

        if any(p_clean.startswith(gs) or gs in p_clean for gs in general_starters) and not has_rag_signal:
            return PromptClassification(
                intent=IntentType.GENERAL,
                confidence=0.98,
                explanation="General world knowledge / culture question.",
            )

        # Check for speech, presentation script, pitch, hackathon explanation, or creative writing
        presentation_keywords = [
            "judge", "judges", "jury", "presentation", "present to", "presenting", "pitch", "pitching",
            "speech", "explain it to", "explain to the", "explain to", "hackathon",
            "anchor", "anchoring", "youtube", "video script", "podcast", "roleplay", "movie", "drama", "skit", "standup",
        ]
        non_code_writing = [
            "write an essay", "write a letter", "write a story", "write a speech", "write a poem",
            "write an email", "write an application", "write a proposal", "write a blog", "write an article",
            "essay on", "letter to", "speech on", "poem on", "story about",
        ]
        non_code_terms = [
            "code of conduct", "code of ethics", "dress code", "pin code", "pincode", "zip code", "zipcode",
            "area code", "promo code", "coupon code", "bar code", "barcode", "qr code", "source of truth",
        ]

        if any(term in p_clean for term in non_code_terms) or any(nc in p_clean for nc in non_code_writing):
            return PromptClassification(
                intent=IntentType.GENERAL,
                confidence=1.0,
                explanation="Detected non-programming text composition or general inquiry.",
            )

        is_presentation_script = (
            ("script" in p_clean and any(pk in p_clean for pk in presentation_keywords))
            or any(f"script to {act}" in p_clean for act in ["explain", "present", "pitch", "introduce", "showcase", "convince", "deliver"])
            or any(f"script for {act}" in p_clean for act in ["judges", "the judges", "presentation", "the presentation", "pitch", "hackathon", "speech", "demo", "judging"])
            or any(pk in p_clean for pk in [
                "explain to judges", "explain it the judges", "explain to the judges", "explain it to the judges",
                "pitch to judges", "pitch to the judges", "pitch deck", "pitch our project", "pitch my project"
            ])
        )
        code_script_indicators = [
            "python script", "bash script", "shell script", "powershell script", "sh script",
            "batch script", "test script", "automation script", "scraping script", "selenium script",
            ".py", ".sh", ".ps1", "powershell", "python code", "bash code"
        ]
        if is_presentation_script and not any(cs in p_clean for cs in code_script_indicators):
            return PromptClassification(
                intent=IntentType.GENERAL,
                confidence=1.0,
                explanation="Detected presentation, pitch, speech, or explanatory verbal script request.",
            )

        # Check for code generation requests across any programming language
        coding_verbs = ["write a", "write", "create a", "create", "build a", "build", "generate a", "generate", "implement a", "implement", "code a", "code", "develop a"]
        code_targets = ["script", "function", "program", "html", "page", "app", "algorithm", "class", "login page", "code"]
        lang_keywords = ["python", "c++", "cpp", "c language", "in c", "javascript", "node.js", "nodejs", "powershell", "bash", "java", "rust", "golang", "go program"]

        is_coding_request = (
            any(f"{v} {t}" in p_clean for v in ["write a", "create a", "build a", "generate a", "implement a", "code a", "develop a"] for t in code_targets)
            or any(f"{v} {l}" in p_clean for v in ["write a", "write", "code a", "code in", "code", "create a", "create"] for l in lang_keywords)
            or (any(p_clean.startswith(f"{v} ") for v in ["write", "create", "build", "generate", "code"]) and any(
                ext in p_clean for ext in [".py", ".html", ".js", ".css", ".c", ".cpp", ".ps1", ".java", ".rs", ".go", "python", "javascript", "c++", "c language"]
            ))
        )

        if is_coding_request and not any(w in p_clean for w in ("modify existing", "edit existing", "patch existing")):
            # Extract target path if specified (e.g. index.html, main.cpp)
            target_path = None
            path_match = re.search(r"([a-zA-Z0-9_\-\.\/]+\.(?:py|html|js|css|json|txt|c|cpp|h|hpp|ps1|sh|java|rs|go))", prompt)
            if path_match:
                target_path = path_match.group(1)

            return PromptClassification(
                intent=IntentType.CODING,
                confidence=0.98,
                explanation="Request to generate new code or standalone file.",
                target_path=target_path,
            )

        return None

    def _heuristic_fallback(self, prompt: str) -> PromptClassification:
        """Comprehensive rule-based fallback classification."""
        p = prompt.lower().strip()

        # Check presentation / pitch / speech guard in fallback
        presentation_keywords = [
            "judge", "judges", "jury", "presentation", "present to", "presenting", "pitch", "pitching",
            "speech", "explain it to", "explain to the", "explain to", "hackathon",
            "anchor", "anchoring", "youtube", "video script", "podcast", "roleplay", "movie", "drama", "skit", "standup",
        ]
        if ("script" in p and any(pk in p for pk in presentation_keywords)) or any(
            ph in p for ph in (
                "explain to judges", "explain it the judges", "explain to the judges", "pitch to judges", "pitch deck",
                "write an essay", "write a letter", "write a speech", "write an email"
            )
        ):
            return PromptClassification(
                intent=IntentType.GENERAL,
                confidence=1.0,
                explanation="Heuristic match for presentation, speech, or text composition.",
            )

        # 1. File recall / locations
        if any(w in p for w in ("where is the file", "where did you save", "file location", "remembered files", "remember file")):
            return PromptClassification(
                intent=IntentType.FILE_SEARCH,
                explanation="Heuristic match for file location recall.",
                is_file_recall=True,
            )

        # 2. Directory tree / files
        if any(w in p for w in ("folder structure", "tree", "directory", "list files", "find file", "search file")):
            is_tree = any(w in p for w in ("tree", "structure", "folders"))
            return PromptClassification(
                intent=IntentType.FILE_SEARCH,
                explanation="Heuristic match for file or directory exploration.",
                is_tree_request=is_tree,
            )

        # 3. File edits
        if any(w in p for w in ("modify file", "edit file", "update file", "patch file", "change line")):
            path_match = re.search(r"([a-zA-Z0-9_\-\.\/]+\.[a-zA-Z0-9]+)", prompt)
            return PromptClassification(
                intent=IntentType.FILE_EDIT,
                explanation="Heuristic match for file modification.",
                target_path=path_match.group(1) if path_match else None,
            )

        # 4. Multi-language Coding
        coding_signals = [
            "write code", "write a program", "write a function", "write an algorithm", "write script", "write a script",
            "write python", "write cpp", "write c++", "write java", "write javascript", "write html", "write bash",
            "python", "c++", "cpp", "javascript", "powershell", "golang", "rust code", "java code",
            "def ", "class ", "int main", "return 0", "function", "implement algorithm", "implement a",
            "html page", "html code", "css styling", "sql query", "write query"
        ]
        if any(w in p for w in coding_signals) or (
            any(w in p for w in ("write", "create", "build", "generate", "code"))
            and any(lang in p for lang in ("python", "c++", "cpp", "javascript", "powershell", "bash", "html", "java", "rust", "go", "sql", "function", "program"))
        ):
            return PromptClassification(
                intent=IntentType.CODING,
                explanation="Heuristic match for multi-language coding request.",
            )

        # 5. RAG
        if any(w in p for w in ("document", "manual", "sop", "policy", "pdf", "knowledge base")):
            return PromptClassification(
                intent=IntentType.RAG_QUERY,
                explanation="Heuristic match for knowledge base query.",
            )

        # 6. Default General
        return PromptClassification(
            intent=IntentType.GENERAL,
            explanation="Default fallback to general reasoning.",
        )
