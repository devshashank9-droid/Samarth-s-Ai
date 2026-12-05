# SAMARTH'S AI WORKBENCH - SYSTEM SPECIFICATION & ARCHITECTURE MANIFEST

> **System Name:** Samarth's AI Workbench  
> **Version:** 2.1 (Air-Gapped, Multi-Language, Acoustic & Autonomous)  
> **Creators & Developers:** Developed by **Devill KK 😈😈assisted by Shashank Dev, and co-assisted by team Code Samarth.**  
> **Architecture Nature:** 100% Offline, Local-First, Sovereign AI Operating System  
> **Primary Address:** Respectfully addresses the user as **Sir** (or **Ma'am** when female context is indicated).  

---

## 1. COMPLETE PYTHON LIBRARIES & SYSTEM DEPENDENCIES

All libraries operate strictly locally with zero external network connectivity or cloud telemetry.

### A. Speech Processing & Acoustic Interface
| Library Name | Purpose & Subsystem Role | Offline / Local Operation Mode |
| :--- | :--- | :--- |
| **`faster-whisper`** | State-of-the-art local Speech-to-Text (STT) inference using CTranslate2 engine. | Runs `tiny.en` quantized model on CPU in ~0.2s with zero network access. |
| **`sounddevice`** | Low-latency audio stream capture from laptop microphone at 16 kHz mono float32. | Direct Windows audio API interface (WASAPI / DirectSound / MME). |
| **`soundfile`** | Reading and writing WAV audio files and memory buffer conversion. | Native C `libsndfile` wrapper. |
| **`numpy`** | Numerical array processing, RMS calculation, peak transient energy, dynamic gain boost, and crest-factor analysis for acoustic clap detection. | High-performance compiled C/BLAS array math. |
| **`pyttsx3`** | Local Text-to-Speech (TTS) synthesis. | Uses native Windows **Microsoft SAPI5** speech engine; completely offline with no network requirement. |

### B. LLM Orchestration & Client Engine
| Library Name | Purpose & Subsystem Role | Offline / Local Operation Mode |
| :--- | :--- | :--- |
| **`ollama`** | Official Python API client for local Ollama server integration. | Communicates strictly via `http://localhost:11434`. |
| **`httpx`** | HTTP/REST client for streaming token completions, model listing, and connection management. | Strictly localhost communication with exponential backoff and connection error normalizing. |
| **`pydantic`** | Strong schema validation, typed data structures, and serialization across all subsystems. | Data models for tickets, execution results, history records, and classifications. |
| **`pyyaml`** | Parsing system configuration files (`config.yaml`) and mapping environment settings. | Local filesystem configuration reader. |

### C. Air-Gapped Local RAG & Vector Database
| Library Name | Purpose & Subsystem Role | Offline / Local Operation Mode |
| :--- | :--- | :--- |
| **`chromadb`** | Local embedded vector database for storing document chunk embeddings and performing semantic vector similarity search. | Embedded DuckDB/SQLite persistent storage; zero cloud telemetry. |

### D. Universal Document Parsing & Extraction
| Library Name | Purpose & Subsystem Role | Offline / Local Operation Mode |
| :--- | :--- | :--- |
| **`PyMuPDF` (`fitz`)** | Ultra-fast PDF document parsing, page-by-page extraction, and structure analysis. | High-performance MuPDF C library wrapper. |
| **`python-docx`** | Microsoft Word (.docx) document extraction and paragraph structure extraction. | Direct XML archive parser. |
| **`openpyxl`** | Microsoft Excel (.xlsx/.xls) spreadsheet parsing, tabular data, and formula extraction. | Native Excel workbook processor. |
| **`pytesseract`** | Optical Character Recognition (OCR) fallback for scanned PDFs and images. | Invokes local Tesseract-OCR binary engine. |

### E. Sandboxing & Security Inspection
| Library Name | Purpose & Subsystem Role | Offline / Local Operation Mode |
| :--- | :--- | :--- |
| **`psutil`** | Subprocess monitoring, memory usage tracking (RSS MB), process termination, and recursive process tree cleanup (`_kill_process_tree`). | Native Windows process management. |
| **`ast`** | Standard Python Abstract Syntax Tree parser for static code analysis, forbidden module/builtin detection, and sandbox escape prevention. | Python built-in static inspection. |

### F. Terminal UI, Acoustic Capture & Formatting
| Library Name | Purpose & Subsystem Role | Offline / Local Operation Mode |
| :--- | :--- | :--- |
| **`rich`** | Terminal rendering: Markdown formatting, syntax-highlighted code blocks, tables, panels, live spinners, and progress countdown bars. | Terminal ANSI escape sequencing. |
| **`msvcrt`** | Non-blocking Windows keyboard buffer polling (`kbhit()`, `getwch()`) for simultaneous keyboard prompt entry and background clap detection. | Windows C runtime input library. |

### G. Testing & Quality Assurance
| Library Name | Purpose & Subsystem Role | Offline / Local Operation Mode |
| :--- | :--- | :--- |
| **`pytest`** | Automated testing suite for unit tests, sandbox security tests, voice interface tests, and full workbench integration tests. | Local test runner. |
| **`anyio`** | Asynchronous concurrency library supporting async test fixtures and coroutines. | Local async runtime. |

### H. Core Python Standard Libraries Used
- **`sqlite3`**: Embedded database for chat history and persistent file location memory.
- **`subprocess`**: Sandboxed compilation and process execution for Python, C, C++, Node.js, and PowerShell.
- **`threading`**: Concurrent background listeners for acoustic double-clap detection and non-blocking I/O.
- **`difflib`**: Unified diff generation for Human-in-the-Loop file modification proposals.
- **`shutil`**: Executable path discovery (`which`), file copy, and `.bak` backup creation.
- **`pathlib`**: Cross-platform filesystem path manipulation and resolution.
- **`re`**: Regex parsing for code fence extraction, token sanitization, and intent heuristic guards.
- **`time` / `datetime`**: High-precision performance timing and ISO 8601 timestamps.
- **`uuid`**: Globally unique identifiers for edit tickets, sessions, and sandbox directories.
- **`logging`**: Structured logging with rotating levels across all workbench subsystems.

---

## 2. COMPLETE MODELS SPECIFICATION

All models run 100% locally on the user's host machine via the local Ollama server (`http://localhost:11434`) and local quantized CTranslate2 engines. Zero data ever leaves the development machine.

| Model / Engine Identifier | Provider & Base Architecture | Role in Samarth's AI Workbench | Parameters & Context | Operational Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`llama3.2:latest`** | Meta / Llama 3.2 | **Primary High-Speed Coding, General Reasoning & Routing Engine** | 3.2B parameters, 2048 VRAM context | Fits 100% in GPU VRAM (`size_vram == size` ~2.3GB). Generates code & answers in **0.5s - 2s** at 35-50 tokens/sec. Zero timeouts. |
| **`qwen2.5-coder:latest`** | Alibaba Cloud / Qwen2.5-Coder | **Deep Coding Fallback & Heavy Multi-Language Engine** | 7.6B parameters, 2048 VRAM context | Available locally as secondary engine for complex multi-module code generation. |
| **`nomic-embed-text:latest`** | Nomic AI | **Local Embedding Engine for ChromaDB RAG** | 137M parameters, 768-dim embeddings, 8k context | Generates air-gapped vector embeddings for ingested documents and queries. |
| **`faster-whisper` (`tiny.en`)** | OpenAI / Systran | **Local Speech-to-Text (STT)** | ~39M parameters, INT8 quantized for CPU | Transcribes spoken English in **~0.2 seconds** with greedy decoding (`beam_size=1`). |
| **`Microsoft SAPI5`** | Microsoft Windows | **Local Text-to-Speech (TTS)** | Native Windows OS Speech Engine | Synthesizes clean spoken audio through laptop speakers without internet. |
| **`llama3.1:latest`** *(Available)* | Meta / Llama 3.1 | **Deep Reasoning & Heavy Analysis** | 8B parameters | Available in local Ollama repository for heavy offline reasoning. |
| **`gemma3:4b`** *(Available)* | Google / Gemma 3 | **Lightweight Multimodal / Secondary Reasoning** | 4B parameters | Available locally for alternative inference tasks. |

---

## 3. COMPLETE FEATURES INVENTORY (ALL BUILT SUBSYSTEMS)

### Feature 1: Custom Identity, Persona & Creator Attribution
- **Custom Identity**: Always identifies strictly as **"Samarth's AI"**.
- **Creator Credits**: If asked who created, developed, or made it, strictly attributes:
  > *"Sir, my name is Samarth's AI. I was developed by Devill KK 😈😈assisted by Shashank Dev, and co-assisted by team Code Samarth. I am ready to serve you, Sir."*
- **Respectful Address**: Addresses the user as **Sir** in every spoken and written response (or **Ma'am** if female context is indicated).
- **Brand Secrecy**: Strictly forbidden from mentioning underlying model brand names (Llama, Qwen, Gemma, Meta, Alibaba, etc.) when answering about itself.
- **Output Sanitization Guard**: Automatically intercepts and purges any residual references to *"sovereign AI"* or *"sovereign, air-gapped assistant"*.

### Feature 2: Acoustic Double-Clap Activation (`👏 👏`)
- **Hands-Free Activation**: Clapping twice anywhere while sitting at the prompt activates the microphone mode immediately.
- **Intel Smart Sound Technology Optimization**: Calibrated for laptop digital microphone arrays (which attenuate room audio). Uses adaptive thresholding `max(0.012, ambient * 2.2)` and transient energy flux detection ($\Delta \text{peak} > 0.008$) to reliably catch room claps.
- **Instant Visual Feedback**: On the first clap, the terminal prints `👏 (1/2)` to acknowledge receipt and await the second clap within `0.08s - 1.10s`.
- **Background Threaded Listener**: Runs concurrently without blocking keyboard input, with thread-safe `pause()` and `resume()` during speech.

### Feature 3: Dynamic Voice Activity Detection (VAD) & Silence Cutoff
- **Automatic Speech Onset**: Starts recording audio automatically the moment the user starts speaking.
- **Pre-Roll Audio Ring Buffer**: Buffers ~384ms before voice onset so the first syllable is never clipped.
- **Dynamic Silence Cutoff (0.8s)**: Automatically stops recording and begins transcription as soon as the user finishes speaking.
- **Peak Software Gain Normalization**: Automatically boosts quiet microphone input up to 400x for crystal-clear transcription.
- **Contextual Spoken Response Filter**: Sanitizes markdown, emojis, code blocks, and URLs so spoken output through Windows SAPI5 TTS sounds natural and concise.

### Feature 4: Ultra-Fast Response Engine & Live Token Streaming
- **Conversational Speed (40x–50x Speedup)**: End-to-end turnaround time reduced from 50+ seconds down to **0.03s** (identity/greetings/clock) and **~1–3s** (general queries).
- **0 ms Deterministic Rule Guards**: Identity questions, greetings, system clock, and folder trees bypass the LLM router for instant 0 ms response.
- **In-Memory Model Pinning**: Keeps `llama3.2:3b` warm in RAM using `keep_alive="1h"`.
- **Live Real-Time Token Streaming**: Streams tokens character-by-character directly to the terminal as Ollama produces them, providing visual feedback in under **800ms**.

### Feature 5: Multi-Language Autonomous Coding Agent
- **Universal Multi-Language Support**: Can plan, generate, compile, and execute code in:
  - **Python** (`.py`)
  - **C** (`.c`) — compiled via MinGW GCC
  - **C++** (`.cpp`) — compiled via MinGW G++
  - **JavaScript** (`.js`) — executed via Node.js runtime
  - **PowerShell** (`.ps1`) — executed via Windows PowerShell
  - **HTML / Web** (`.html`) — document structure verification and inline JavaScript syntax checking
  - **Other Languages** (Java, Rust, Go) — auto-detected and executed if compiler is on host, or syntax-validated.
- **Language-Aware Planning & Synthesis**: Generates language-specific idiomatic code, standard libraries, type declarations, and runnable entry points (`int main()`, `if __name__ == '__main__':`).
- **Universal Code Extractor**: Robustly extracts code from markdown fences across all language tags.

### Feature 6: Universal Sandboxed Execution Engine
- **Hardware Compilers & Interpreters Connected**:
  - `python`: Active `.venv\Scripts\python.exe`
  - `gcc`: `C:\MinGW\bin\gcc.exe`
  - `g++`: `C:\MinGW\bin\g++.exe`
  - `node`: `C:\Users\devsh\.gemini\antigravity\bin\node.exe`
  - `powershell`: `C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe`
- **Two-Stage Execution Pipeline**:
  - Stage A (Compilation): Captures compiler warnings and syntax errors from `gcc`/`g++`.
  - Stage B (Runtime): Runs binary or script with 30s timeout, memory monitoring (psutil), and recursive process cleanup.
- **AST Security Validator (Python)**: Blocks dangerous imports (`socket`, `subprocess`, `requests`, `urllib`, `pty`) and dangerous built-ins (`eval`, `exec`, `os.system`).

### Feature 7: Live Autonomous Self-Healing Error Correction Loop
- **Closed-Loop Execution & Repair**: Runs code live in the sandbox. If compilation fails or runtime crashes:
  1. Captures full compiler diagnostics (file, line number, syntax error) and runtime stack traces.
  2. Passes the failing code + exact error trace back into `qwen2.5-coder:latest`.
  3. Diagnoses the root cause (e.g. missing header, type mismatch, undefined variable, syntax error).
  4. Generates repaired, complete code.
  5. Recompiles and re-executes up to `max_retries` (default 3) until execution succeeds with exit code 0.
- **Detailed Verification Report**: Generates an audit report showing each cycle's status, compiler errors, repair diagnosis, duration, and peak memory.

### Feature 8: Persistent File Location Memory Store
- **SQLite-Backed File Location Memory**: Backed by `file_locations` table in `logs/chat_history.db`.
- **Automatic Tracking**: Automatically records every file created, modified, saved, or proposed by the coding agent or file manager.
- **Fields Tracked**: `file_path`, `absolute_path`, `file_name`, `language`, `action`, `purpose`, `session_id`, `created_at`, `last_accessed_at`.
- **Instant Location Recall**: Asking *"where is the file?"*, *"where did you save the script?"*, or *"what files do you remember?"* immediately returns exact paths, languages, actions, and timestamps.
- **Dedicated CLI Command (`/files`)**: Renders a formatted Rich table of all remembered files.

### Feature 9: Air-Gapped Local RAG Knowledge Base
- **Multi-Format Ingestion**: Ingests PDF (`PyMuPDF`), Word (.docx), Excel (.xlsx), code, and text files.
- **Deterministic Recursive Chunking**: Splits documents into semantically coherent chunks with token overlap.
- **Persistent ChromaDB Vector Store**: Indexes chunks with `nomic-embed-text` embeddings.
- **Grounded Attribution**: Responses cite exact document sources and similarity distances.
- **CLI Ingestion Command (`/rag <filepath>`)**: Ingest any document directly into the vector store.

### Feature 10: Local File Explorer & Human-in-the-Loop Safe Editor
- **Authentic Disk Directory Tree (`/tree`)**: Reads actual filesystem structure up to configurable depth.
- **Smart Directory Filtering**: Automatically filters out `.venv`, `venu`, `node_modules`, `__pycache__`, `.git`, `.pytest_cache`.
- **Two-Phase Editing with Confirmation**:
  - Phase 1: Generates an `EditTicket` with unified diff preview.
  - Phase 2: Modification or creation is applied **ONLY** after user explicitly confirms (`/confirm <ticket_id> yes`).
- **Automatic `.bak` Backup**: Always backs up existing files prior to applying edits.

### Feature 11: Persistent Chat History Store
- **SQLite Database (`logs/chat_history.db`)**: Persists all session records, user messages, assistant responses, model provenance, and invoked tool names.
- **Session Management**: Start a new session anytime with `/new`.
- **History Viewer (`/history`)**: Renders a chronological table of all turns in the active session.

### Feature 12: Interactive Terminal CLI (`run_cli.py`)
- **Rich Terminal UI**: Startup banner, syntax highlighting per language, live status spinners, and progress meters.
- **CLI Commands Available**:
  - `👏 Double Clap`: Hands-free acoustic microphone activation.
  - `/clap-test`: 5-second live visual microphone meter to test clap detection levels.
  - `/mic`: Open microphone (dynamic speech/silence detection).
  - `/mic [seconds]`: Record microphone for fixed duration with progress countdown.
  - `/clap`: Enter continuous hands-free double clap mode.
  - `/files`: Display all remembered file locations in persistent memory.
  - `/tree`: Display actual project directory tree on disk.
  - `/rag <path>`: Ingest PDF/Word/Excel document into local vector store.
  - `/tickets`: View pending edit tickets awaiting confirmation.
  - `/confirm <id> <y|n>`: Confirm or reject a pending file edit ticket.
  - `/models`: List all locally installed Ollama models.
  - `/history`: Display current session message history table.
  - `/new`: Start a fresh chat session.
  - `/exit`: Cleanly terminate background threads and shutdown.

### Feature 13: 100% Offline & Air-Gapped Assurance
- Zero external internet access or third-party cloud API dependencies.
- All neural network inference executes purely on local hardware via localhost Ollama and local libraries.
- Suitable for defense, confidential industrial, and classified air-gapped environments.

---

## 4. DIRECTORY & CODEBASE ARCHITECTURE

```text
Samarth's Ai/
├── backend/
│   ├── coding_agent.py          # Multi-language autonomous coding agent & self-healing loop
│   ├── config/
│   │   ├── config.yaml          # System configuration (Ollama, models, sandbox limits)
│   │   └── loader.py            # Typed Pydantic configuration loader
│   ├── document/
│   │   └── extractor.py         # Universal document parsing (PDF, Word, Excel, Images)
│   ├── memory/
│   │   ├── chat_history.py      # SQLite persistent session and message store
│   │   └── file_memory.py       # SQLite persistent file location memory store
│   ├── models/
│   │   ├── ollama_client.py     # Local Ollama client with retry, streaming, and options
│   │   └── registry.py          # Dynamic model registry and fallback resolver
│   ├── orchestrator/
│   │   ├── agent.py             # Master orchestrator, identity enforcement, and router dispatch
│   │   └── router.py            # Intent router with 0 ms fast heuristic guards
│   ├── rag/
│   │   └── vector_store.py      # ChromaDB vector store integration with nomic-embed-text
│   └── tools/
│       ├── code_executor.py     # Universal sandboxed executor (Python, C, C++, Node.js, PowerShell)
│       ├── file_manager.py      # Safe local file explorer & Human-in-the-Loop ticket editor
│       └── voice_interface.py   # Acoustic clap detector, faster-whisper STT & pyttsx3 TTS
├── generated/
│   └── workspace/               # Sandboxed execution directory for generated code
├── logs/
│   └── chat_history.db          # Embedded SQLite database (sessions, messages, file_locations)
├── tests/
│   ├── test_file_memory.py      # Tests for persistent file location memory
│   ├── test_identity.py         # Tests for Samarth's AI identity & creator attribution
│   ├── test_multilang_executor.py # Tests for universal multi-language execution
│   ├── test_multilang_healing.py  # Tests for multi-language self-healing repair loop
│   ├── test_patch_fixes.py      # Tests for router heuristics and file manager
│   ├── test_voice_interface.py  # Tests for acoustic clap detection and VAD
│   └── test_workbench_full.py   # Full integration test suite
├── run_cli.py                   # Rich interactive terminal interface
├── SAMARTH_AI_SPECIFICATION.md  # Complete system manifest and architecture documentation
└── requirements.txt             # Python package dependencies
```

---

## 5. HARDWARE & COMPILER VERIFICATION ON HOST

- **Operating System**: Windows (AMD64)
- **Local Python Environment**: `.\.venv\Scripts\python.exe` (Python 3.14)
- **C Compiler**: `C:\MinGW\bin\gcc.exe` (MinGW GCC 6.3.0)
- **C++ Compiler**: `C:\MinGW\bin\g++.exe` (MinGW G++ 6.3.0)
- **JavaScript Runtime**: `C:\Users\devsh\.gemini\antigravity\bin\node.exe` (Node.js v20.18.0)
- **PowerShell Runtime**: `C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe` (PowerShell 5.1)
- **Microphone Hardware**: `Microphone Array (Intel(R) Smart Sound Technology for Digital Microphones)` (WASAPI device index 1)
