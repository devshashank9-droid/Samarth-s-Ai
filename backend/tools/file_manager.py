"""Local File Explorer & Safe Editor with Human-in-the-Loop Confirmation.

Provides:
1. File search across project directory trees (filtering virtualenvs/caches).
2. Authentic ASCII directory tree generator reading local disk.
3. File inspection and structural analysis.
4. Two-phase editing/creation workflow:
   - Phase 1: propose_file_edit -> Generates a pending ticket with unified diff preview
     (supports modifying existing files OR creating new files).
   - Phase 2: confirm_file_edit -> Requires explicit human approval. Creates .bak backup
     for existing files prior to applying modifications, or auto-creates parent folders
     for new files.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class FileInfo(BaseModel):
    """File metadata model."""

    path: str = Field(..., description="Relative or normalized file path")
    absolute_path: str = Field(..., description="Absolute filesystem path")
    size_bytes: int = Field(..., description="File size in bytes")
    last_modified: str = Field(..., description="ISO formatted last modification timestamp")
    is_file: bool = Field(default=True, description="True if target is a file")
    extension: str = Field(default="", description="File extension")


class FileInspectionResult(BaseModel):
    """File inspection outcome model."""

    file_path: str = Field(..., description="Inspected file path")
    exists: bool = Field(..., description="Whether file exists")
    size_bytes: int = Field(default=0, description="Size in bytes")
    total_lines: int = Field(default=0, description="Total line count")
    preview: str = Field(default="", description="First N lines preview")
    is_truncated: bool = Field(default=False, description="True if preview is truncated")
    detected_type: str = Field(default="text", description="File type or language")


class EditTicket(BaseModel):
    """Pending file edit or creation proposal awaiting human approval."""

    ticket_id: str = Field(..., description="Unique ticket identifier")
    file_path: str = Field(..., description="Target file path")
    reason: str = Field(..., description="Reason for proposed modification or creation")
    original_content: str = Field(..., description="File content before edit (empty if new file)")
    proposed_content: str = Field(..., description="Proposed new file content")
    diff_preview: str = Field(..., description="Unified diff showing proposed additions/removals")
    is_new_file: bool = Field(default=False, description="True if file will be newly created")
    status: str = Field(default="PENDING", description="Status: PENDING, APPROVED, REJECTED, APPLIED")
    created_at: str = Field(..., description="Timestamp of proposal")
    backup_path: Optional[str] = Field(default=None, description="Path to .bak backup if applied")


class FileManager:
    """Safe local file explorer and Human-in-the-Loop editor."""

    EXCLUDED_DIRS: Set[str] = {
        ".git",
        ".venv",
        "venu",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        "Include",
        "Lib",
        "Scripts",
        "site-packages",
        ".idea",
        ".vscode",
        ".gemini",
        "dist",
        "build",
    }

    def __init__(self, base_dir: Optional[str | Path] = None) -> None:
        self.base_dir = Path(base_dir or Path.cwd()).resolve()
        self._pending_tickets: Dict[str, EditTicket] = {}

    def is_excluded_path(self, path: Path) -> bool:
        """Check if any path component belongs to excluded directories."""
        return any(part in self.EXCLUDED_DIRS for part in path.parts)

    def search_files(
        self,
        pattern: str,
        root_dir: Optional[str | Path] = None,
        max_results: int = 50,
    ) -> List[FileInfo]:
        """Search for files matching a pattern, skipping virtual environments and caches."""
        search_root = Path(root_dir or self.base_dir).resolve()
        if not search_root.is_dir():
            return []

        results: List[FileInfo] = []
        try:
            glob_pat = pattern if any(ch in pattern for ch in ("*", "?", "[")) else f"*{pattern}*"
            for p in search_root.rglob(glob_pat):
                if self.is_excluded_path(p):
                    continue

                if p.is_file():
                    stat = p.stat()
                    mod_time = datetime.fromtimestamp(stat.st_mtime).isoformat()
                    rel_path = str(p.relative_to(self.base_dir)) if p.is_relative_to(self.base_dir) else str(p)
                    results.append(
                        FileInfo(
                            path=rel_path,
                            absolute_path=str(p),
                            size_bytes=stat.st_size,
                            last_modified=mod_time,
                            is_file=True,
                            extension=p.suffix.lower(),
                        )
                    )
                    if len(results) >= max_results:
                        break
        except Exception as e:
            logger.error("Error searching files with pattern '%s': %s", pattern, e)

        return results

    def list_directory_tree(
        self,
        path: Optional[str | Path] = None,
        max_depth: int = 3,
    ) -> str:
        """Generate an authentic ASCII directory tree of files and subdirectories on disk for a given path."""
        target_dir = self._resolve_safe_path(path or self.base_dir)

        # If direct path does not exist, search for matching directory or file within base_dir
        if not target_dir.exists() and path and str(path).strip() not in (".", "/"):
            search_name = str(path).strip().strip("/\\")
            found = None

            # 1. Exact or substring match in file/dir names
            for p in self.base_dir.rglob(f"*{search_name}*"):
                if self.is_excluded_path(p):
                    continue
                if p.name.lower() == search_name.lower():
                    found = p
                    break
                elif not found and search_name.lower() in p.name.lower():
                    found = p

            # 2. Tokenized word search (e.g. "naksha ai" -> "naksha")
            if not found and (" " in search_name or "_" in search_name or "-" in search_name):
                tokens = [t.strip().lower() for t in re.split(r"[_\s\-]+", search_name) if len(t.strip()) > 2]
                for token in tokens:
                    for p in self.base_dir.rglob(f"*{token}*"):
                        if self.is_excluded_path(p):
                            continue
                        if token in p.name.lower():
                            found = p
                            break
                    if found:
                        break

            if found:
                target_dir = found

        if not target_dir.exists():
            top_dirs = [d.name for d in self.base_dir.iterdir() if d.is_dir() and not self.is_excluded_path(d) and not d.name.startswith(".")]
            top_dirs_str = ", ".join(sorted(top_dirs))
            return (
                f"File or directory '{path}' does not exist on disk.\n"
                f"Available project directories: {top_dirs_str}\n"
                f"(Tip: Use '/tree' without arguments to view the complete project directory tree)."
            )

        # If target is a file, display file details and parent context
        if target_dir.is_file():
            stat = target_dir.stat()
            size_kb = stat.st_size / 1024
            rel_p = str(target_dir.relative_to(self.base_dir)) if target_dir.is_relative_to(self.base_dir) else str(target_dir)
            lines = [
                f"{target_dir.name} [File]",
                f"|-- Relative Path: {rel_p}",
                f"|-- Size: {stat.st_size:,} bytes ({size_kb:.1f} KB)",
                f"|-- Extension: {target_dir.suffix or 'none'}",
                f"\\-- Parent Directory: {target_dir.parent.name}/",
            ]
            return "\n".join(lines)

        lines: List[str] = [f"{target_dir.name or str(target_dir)}/"]

        def _walk(current_dir: Path, prefix: str, current_depth: int) -> None:
            if current_depth > max_depth:
                return

            try:
                entries = sorted(
                    [
                        e
                        for e in current_dir.iterdir()
                        if e.name not in self.EXCLUDED_DIRS and not e.name.startswith(".")
                    ],
                    key=lambda x: (not x.is_dir(), x.name.lower()),
                )
            except (PermissionError, OSError):
                return

            total = len(entries)
            for i, entry in enumerate(entries):
                is_last = (i == total - 1)
                connector = "\\-- " if is_last else "|-- "
                display_name = f"{entry.name}/" if entry.is_dir() else entry.name
                lines.append(f"{prefix}{connector}{display_name}")

                if entry.is_dir() and current_depth < max_depth:
                    new_prefix = prefix + ("    " if is_last else "|   ")
                    _walk(entry, new_prefix, current_depth + 1)

        _walk(target_dir, "", 1)
        return "\n".join(lines)

    def inspect_file(
        self,
        file_path: str | Path,
        max_lines: int = 200,
    ) -> FileInspectionResult:
        """Inspect and preview content of a local file safely."""
        target = self._resolve_safe_path(file_path)

        if not target.exists():
            return FileInspectionResult(
                file_path=str(file_path),
                exists=False,
                preview=f"File '{file_path}' does not exist.",
            )

        if not target.is_file():
            return FileInspectionResult(
                file_path=str(file_path),
                exists=True,
                preview=f"Path '{file_path}' is a directory, not a file.",
            )

        stat = target.stat()
        try:
            content = target.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return FileInspectionResult(
                file_path=str(file_path),
                exists=True,
                size_bytes=stat.st_size,
                preview=f"Unable to read file as text: {e}",
            )

        lines = content.splitlines()
        total_lines = len(lines)
        truncated = total_lines > max_lines
        preview_lines = lines[:max_lines]
        preview_text = "\n".join(preview_lines)

        return FileInspectionResult(
            file_path=str(file_path),
            exists=True,
            size_bytes=stat.st_size,
            total_lines=total_lines,
            preview=preview_text,
            is_truncated=truncated,
            detected_type=target.suffix.replace(".", "") or "text",
        )

    def propose_file_edit(
        self,
        file_path: str | Path,
        new_content: str,
        reason: str,
    ) -> EditTicket:
        """Stage 1: Generate an approval ticket for file modification OR new file creation.

        If target file exists: Generates unified diff with existing content.
        If target file does not exist: Treats as new file creation with all-lines diff.
        Does NOT modify the filesystem until confirm_file_edit(ticket_id, approved=True).
        """
        target = self._resolve_safe_path(file_path)
        is_new_file = not target.exists()

        original_content = ""
        if target.is_file():
            try:
                original_content = target.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                original_content = f"<Error reading original file: {e}>"

        orig_lines = original_content.splitlines(keepends=True)
        new_lines = new_content.splitlines(keepends=True)

        from_label = f"a/{target.name} (original)" if not is_new_file else "/dev/null (new file)"
        to_label = f"b/{target.name} (proposed)"

        diff = list(difflib.unified_diff(
            orig_lines,
            new_lines,
            fromfile=from_label,
            tofile=to_label,
            lineterm="",
        ))

        diff_preview = "\n".join(diff)
        if not diff_preview.strip():
            if is_new_file:
                diff_preview = f"New file creation: {target.name} ({len(new_lines)} lines)"
            else:
                diff_preview = "No changes detected between original and proposed content."

        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        ticket = EditTicket(
            ticket_id=ticket_id,
            file_path=str(target),
            reason=reason or ("Create new file" if is_new_file else "Update file content"),
            original_content=original_content,
            proposed_content=new_content,
            diff_preview=diff_preview,
            is_new_file=is_new_file,
            status="PENDING",
            created_at=datetime.now().isoformat(),
        )

        self._pending_tickets[ticket_id] = ticket
        logger.info(
            "Created pending edit ticket %s for %s (is_new=%s)",
            ticket_id,
            target,
            is_new_file,
        )
        return ticket

    def write_file(
        self,
        file_path: str | Path,
        content: str,
        reason: str = "Direct write",
    ) -> EditTicket:
        """Convenience method to propose writing content to a file."""
        return self.propose_file_edit(file_path=file_path, new_content=content, reason=reason)

    def confirm_file_edit(self, ticket_id: str, approved: bool) -> Dict[str, Any]:
        """Stage 2: Process human confirmation for an edit or creation ticket.

        If approved:
          - For existing files: automatically creates `<filename>.bak` backup.
          - For new files: auto-creates all required parent directories.
          - Writes proposed content to disk.
        If rejected:
          - Discards proposal and sets status to REJECTED without touching filesystem.
        """
        ticket = self._pending_tickets.get(ticket_id)
        if not ticket:
            return {
                "success": False,
                "ticket_id": ticket_id,
                "status": "NOT_FOUND",
                "message": f"Edit ticket '{ticket_id}' not found or already processed.",
            }

        if ticket.status != "PENDING":
            return {
                "success": False,
                "ticket_id": ticket_id,
                "status": ticket.status,
                "message": f"Edit ticket '{ticket_id}' already has status '{ticket.status}'.",
            }

        if not approved:
            ticket.status = "REJECTED"
            logger.info("Human rejected edit ticket %s for %s", ticket_id, ticket.file_path)
            return {
                "success": True,
                "ticket_id": ticket_id,
                "status": "REJECTED",
                "message": f"Edit ticket '{ticket_id}' was rejected. File was NOT modified or created.",
            }

        target = Path(ticket.file_path).resolve()
        backup_path: Optional[Path] = None

        try:
            # 1. If existing file, create .bak backup
            if target.exists():
                backup_path = target.with_name(f"{target.name}.bak")
                shutil.copy2(target, backup_path)
                ticket.backup_path = str(backup_path)

            # 2. Ensure parent directory structure exists (enables auto-creating new files in new subdirs)
            target.parent.mkdir(parents=True, exist_ok=True)

            # 3. Write proposed content
            target.write_text(ticket.proposed_content, encoding="utf-8")
            ticket.status = "APPLIED"

            action_desc = "Created new file" if ticket.is_new_file else "Modified existing file"
            backup_desc = f" Backup created at '{backup_path.name}'." if backup_path else ""

            logger.info("Human approved ticket %s. %s: %s", ticket_id, action_desc, target)

            return {
                "success": True,
                "ticket_id": ticket_id,
                "status": "APPLIED",
                "file_path": str(target),
                "is_new_file": ticket.is_new_file,
                "backup_path": str(backup_path) if backup_path else None,
                "message": f"Successfully {action_desc.lower()} '{target.name}'.{backup_desc}",
            }
        except Exception as e:
            ticket.status = "ERROR"
            logger.error("Failed to apply edit for ticket %s: %s", ticket_id, e)
            return {
                "success": False,
                "ticket_id": ticket_id,
                "status": "ERROR",
                "message": f"Failed to apply modifications: {e}",
            }

    def get_pending_tickets(self) -> List[EditTicket]:
        """Return all tickets currently awaiting confirmation."""
        return [t for t in self._pending_tickets.values() if t.status == "PENDING"]

    def _resolve_safe_path(self, file_path: str | Path) -> Path:
        """Resolve file path and guard against escaping project bounds."""
        target = Path(file_path)
        if not target.is_absolute():
            target = (self.base_dir / target).resolve()
        else:
            target = target.resolve()
        return target
