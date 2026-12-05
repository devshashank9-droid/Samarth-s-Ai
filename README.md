# Samarth's AI Workbench (v2.1)

> **Autonomous Multi-Language Developer & Offline Sovereign AI Assistant**  
> Developed by **Devill KK 😈😈assisted by Shashank Dev, and co-assisted by team Code Samarth.**  

For the complete technical specification, model parameters, Python libraries, and subsystems documentation, see:  
👉 **[`SAMARTH_AI_SPECIFICATION.md`](SAMARTH_AI_SPECIFICATION.md)**

---

## Quick Start Guide

### 1. Launch Interactive CLI
```powershell
.\.venv\Scripts\python.exe run_cli.py
```

### 2. Available Commands
- **`👏 Double Clap`**: Hands-free acoustic microphone activation (calibrated for Windows laptop Intel Smart Sound mic arrays).
- **`/clap-test`**: Test live microphone sensitivity and clap detection.
- **`/mic`**: Open microphone with dynamic Speech-to-Text & automatic silence cutoff.
- **`/files`**: View all remembered file locations in persistent SQLite memory.
- **`/tree`**: Display actual project directory tree on disk.
- **`/rag <path>`**: Ingest PDF, Word, or Excel files into ChromaDB vector knowledge base.
- **`/tickets`**: View pending Human-in-the-Loop file modification proposals.
- **`/confirm <id> yes`**: Confirm and apply file creation/modification.
- **`/models`**: View installed local Ollama models.
- **`/history`**: View chat session history.
- **`/exit`**: Cleanly exit.

---

## Core Capabilities
- **Multi-Language Coding**: Python, C (MinGW GCC), C++ (MinGW G++), JavaScript (Node.js), PowerShell, and HTML/Web.
- **Live Autonomous Self-Healing**: Compiles and executes code in a sandboxed runner, detects compiler/runtime errors, and iteratively fixes them via `qwen2.5-coder:latest`.
- **Persistent File Memory**: Remembers file locations across turns and sessions (`file_locations` SQLite store).
- **100% Offline & Air-Gapped**: Zero cloud calls, strictly local inference.
