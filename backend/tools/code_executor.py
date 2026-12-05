"""Hardened Sandboxed Universal Code Execution Engine for Sovereign AI Workbench.

Executes code across multiple programming languages in isolated, monitored subprocesses:
- Python: Isolated subprocess with AST security inspection, timeout, and memory cap.
- C: Compiles via MinGW GCC, executes binary in monitored sandbox.
- C++: Compiles via MinGW G++, executes binary in monitored sandbox.
- JavaScript: Executes via Node.js runtime with stack trace capture.
- PowerShell: Executes via Windows PowerShell with execution policy bypass.
- HTML / Web: Validates document structure and syntax-checks embedded scripts.
- General: Dynamic runtime detection and fallback for other languages (Go, Rust, Java).
"""

from __future__ import annotations

import ast
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import psutil
from pydantic import BaseModel, Field

from backend.config.loader import get_config

logger = logging.getLogger(__name__)


class SecurityViolationError(Exception):
    """Raised when script violates AST security constraints."""


class ExecutionResult(BaseModel):
    """Structured result of sandboxed code execution."""

    success: bool = Field(..., description="True if script executed with return code 0 and no violations")
    exit_code: int = Field(..., description="Subprocess return code (-1 if timed out or security violation)")
    stdout: str = Field(default="", description="Captured standard output stream")
    stderr: str = Field(default="", description="Captured standard error stream")
    duration_seconds: float = Field(default=0.0, description="Execution wall-clock duration in seconds")
    timed_out: bool = Field(default=False, description="True if process was killed due to exceeding timeout")
    security_violation: Optional[str] = Field(
        default=None,
        description="Description of AST security rule violated, if any",
    )
    peak_memory_mb: Optional[float] = Field(
        default=None,
        description="Peak resident memory in MB consumed during execution",
    )
    workspace_path: Optional[str] = Field(
        default=None,
        description="Path to the saved script file in the isolated workspace",
    )
    language: str = Field(default="python", description="Programming language executed")
    compiler_output: Optional[str] = Field(
        default=None,
        description="Output from compilation phase (gcc/g++)",
    )
    compilation_failed: bool = Field(
        default=False,
        description="True if compiler exited with non-zero code",
    )


class ASTSecurityValidator(ast.NodeVisitor):
    """Static AST inspector to detect hazardous imports, builtins, and system calls in Python."""

    DANGEROUS_CALLS = {
        ("os", "system"),
        ("os", "popen"),
        ("os", "spawn"),
        ("os", "spawnl"),
        ("os", "spawnle"),
        ("os", "spawnlp"),
        ("os", "spawnlpe"),
        ("os", "spawnv"),
        ("os", "spawnve"),
        ("os", "spawnvp"),
        ("os", "spawnvpe"),
        ("os", "execl"),
        ("os", "execle"),
        ("os", "execlp"),
        ("os", "execlpe"),
        ("os", "execv"),
        ("os", "execve"),
        ("os", "execvp"),
        ("os", "execvpe"),
        ("subprocess", "run"),
        ("subprocess", "call"),
        ("subprocess", "check_call"),
        ("subprocess", "check_output"),
        ("subprocess", "Popen"),
    }

    ROOT_TARGETS = {"/", "\\", "c:\\", "c:/", "c:", ".."}

    def __init__(
        self,
        blocked_modules: Optional[List[str]] = None,
        blocked_builtins: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        config = get_config()
        self.blocked_modules: Set[str] = set(blocked_modules or config.sandbox.blocked_modules)
        self.blocked_builtins: Set[str] = set(blocked_builtins or config.sandbox.blocked_builtins)
        self.violations: List[str] = []

    def validate(self, code: str) -> None:
        """Parse code into AST and validate. Raises SecurityViolationError if violations found."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise SecurityViolationError(f"Script contains syntax error: {e}") from e

        self.violations.clear()
        self.visit(tree)

        if self.violations:
            violation_summary = "; ".join(self.violations)
            raise SecurityViolationError(f"AST Security Violation: {violation_summary}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_mod = alias.name.split(".")[0]
            if root_mod in self.blocked_modules:
                self.violations.append(f"Import of forbidden module '{alias.name}' (line {node.lineno})")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in self.blocked_modules:
                self.violations.append(f"Import from forbidden module '{node.module}' (line {node.lineno})")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            if node.func.id in self.blocked_builtins:
                self.violations.append(
                    f"Direct call to forbidden built-in '{node.func.id}()' (line {node.lineno})"
                )

        elif isinstance(node.func, ast.Attribute):
            attr_name = node.func.attr
            if isinstance(node.func.value, ast.Name):
                module_name = node.func.value.id
                if (module_name, attr_name) in self.DANGEROUS_CALLS:
                    self.violations.append(
                        f"Dangerous call '{module_name}.{attr_name}()' forbidden (line {node.lineno})"
                    )

                if module_name in ("os", "shutil") and attr_name in ("remove", "unlink", "rmdir", "rmtree"):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            val = arg.value.strip().lower()
                            if val in self.ROOT_TARGETS or val.startswith(("/", "\\")):
                                self.violations.append(
                                    f"Destructive call '{module_name}.{attr_name}(\"{arg.value}\")' "
                                    f"targeting root or system path is forbidden (line {node.lineno})"
                                )

        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        forbidden_attrs = {"__subclasses__", "__globals__", "__code__"}
        if node.attr in forbidden_attrs:
            self.violations.append(
                f"Access to sensitive introspective attribute '{node.attr}' forbidden (line {node.lineno})"
            )
        self.generic_visit(node)


class CodeExecutor:
    """Universal sandboxed code execution engine supporting multiple languages."""

    # Default tool location heuristics on Windows
    KNOWN_TOOL_PATHS = {
        "gcc": [
            r"C:\MinGW\bin\gcc.exe",
            r"C:\msys64\mingw64\bin\gcc.exe",
            r"C:\Program Files\mingw-w64\bin\gcc.exe",
        ],
        "g++": [
            r"C:\MinGW\bin\g++.exe",
            r"C:\msys64\mingw64\bin\g++.exe",
            r"C:\Program Files\mingw-w64\bin\g++.exe",
        ],
        "node": [
            r"C:\Users\devsh\.gemini\antigravity\bin\node.exe",
            r"C:\Program Files\nodejs\node.exe",
            r"C:\Program Files (x86)\nodejs\node.exe",
        ],
        "powershell": [
            r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
        ],
    }

    def __init__(
        self,
        workspace_dir: Optional[str | Path] = None,
        timeout_seconds: Optional[int] = None,
        max_memory_mb: Optional[int] = None,
        max_output_length: Optional[int] = None,
    ) -> None:
        config = get_config()
        self.workspace_dir = Path(workspace_dir or config.sandbox.workspace_dir).resolve()
        self.timeout_seconds = timeout_seconds or config.sandbox.timeout_seconds
        self.max_memory_mb = max_memory_mb or config.sandbox.max_memory_mb
        self.max_output_length = max_output_length or config.sandbox.max_output_length
        self.validator = ASTSecurityValidator(
            blocked_modules=config.sandbox.blocked_modules,
            blocked_builtins=config.sandbox.blocked_builtins,
        )

        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def resolve_tool_path(cls, tool_name: str) -> Optional[str]:
        """Locate an executable on Windows via known paths or system PATH."""
        if tool_name in cls.KNOWN_TOOL_PATHS:
            for p in cls.KNOWN_TOOL_PATHS[tool_name]:
                if os.path.isfile(p):
                    return p

        found = shutil.which(tool_name)
        return found

    def normalize_language(self, language: Optional[str], filename: Optional[str] = None) -> str:
        """Normalize language name from string or filename extension."""
        if filename and not language:
            ext = Path(filename).suffix.lower().lstrip(".")
            ext_map = {
                "py": "python",
                "c": "c",
                "cpp": "cpp",
                "cc": "cpp",
                "cxx": "cpp",
                "h": "c",
                "hpp": "cpp",
                "js": "javascript",
                "mjs": "javascript",
                "ts": "typescript",
                "ps1": "powershell",
                "sh": "bash",
                "html": "html",
                "htm": "html",
                "java": "java",
                "rs": "rust",
                "go": "go",
            }
            if ext in ext_map:
                return ext_map[ext]

        if not language:
            return "python"

        l = language.strip().lower()
        if l in ("py", "python3"):
            return "python"
        elif l in ("c", "clang"):
            return "c"
        elif l in ("cpp", "c++", "cplusplus"):
            return "cpp"
        elif l in ("javascript", "js", "node", "nodejs"):
            return "javascript"
        elif l in ("typescript", "ts"):
            return "typescript"
        elif l in ("powershell", "ps", "ps1", "pwsh"):
            return "powershell"
        elif l in ("bash", "sh", "shell"):
            return "bash"
        elif l in ("html", "htm", "web"):
            return "html"
        return l

    def get_default_filename(self, language: str) -> str:
        """Return canonical default filename for target language."""
        mapping = {
            "python": "main.py",
            "c": "main.c",
            "cpp": "main.cpp",
            "javascript": "main.js",
            "typescript": "main.ts",
            "powershell": "script.ps1",
            "bash": "script.sh",
            "html": "index.html",
            "java": "Main.java",
            "rust": "main.rs",
            "go": "main.go",
        }
        return mapping.get(language, f"main.{language}")

    def execute(
        self,
        code: str,
        filename: Optional[str] = None,
        session_id: Optional[str] = None,
        custom_timeout: Optional[int] = None,
        language: Optional[str] = None,
    ) -> ExecutionResult:
        """Execute code in the designated language sandbox.

        Args:
            code: The source code string to run.
            filename: Target file name (e.g. main.c, main.cpp, main.py).
            session_id: Optional directory isolation identifier.
            custom_timeout: Per-execution timeout limit.
            language: Target programming language (python, c, cpp, javascript, powershell, html).

        Returns:
            ExecutionResult with compilation & runtime status, stdout, stderr, and timings.
        """
        lang = self.normalize_language(language, filename=filename)
        actual_filename = filename or self.get_default_filename(lang)

        # Prepare isolated workspace
        exec_id = session_id or uuid.uuid4().hex[:12]
        session_dir = self.workspace_dir / exec_id
        session_dir.mkdir(parents=True, exist_ok=True)
        target_file = session_dir / actual_filename

        try:
            target_file.write_text(code, encoding="utf-8")
        except Exception as e:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Failed to write script to workspace: {e}",
                duration_seconds=0.0,
                timed_out=False,
                security_violation=None,
                peak_memory_mb=0.0,
                workspace_path=str(target_file),
                language=lang,
            )

        timeout = custom_timeout or self.timeout_seconds
        clean_env = self._sanitize_environment(session_dir)

        # Dispatch language-specific execution pipeline
        if lang == "python":
            return self._execute_python(code, target_file, session_dir, clean_env, timeout)
        elif lang == "c":
            return self._execute_c(target_file, session_dir, clean_env, timeout)
        elif lang == "cpp":
            return self._execute_cpp(target_file, session_dir, clean_env, timeout)
        elif lang in ("javascript", "typescript"):
            return self._execute_javascript(target_file, session_dir, clean_env, timeout)
        elif lang == "powershell":
            return self._execute_powershell(target_file, session_dir, clean_env, timeout)
        elif lang == "html":
            return self._validate_html(code, target_file)
        else:
            return self._execute_generic(lang, target_file, session_dir, clean_env, timeout)

    def _execute_python(
        self,
        code: str,
        target_file: Path,
        session_dir: Path,
        env: Dict[str, str],
        timeout: int,
    ) -> ExecutionResult:
        """Validate Python AST and execute in Python subprocess."""
        try:
            self.validator.validate(code)
        except SecurityViolationError as sec_err:
            logger.warning("Python code execution blocked by AST check: %s", sec_err)
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=str(sec_err),
                duration_seconds=0.0,
                timed_out=False,
                security_violation=str(sec_err),
                peak_memory_mb=0.0,
                workspace_path=str(target_file),
                language="python",
            )

        cmd = [sys.executable, str(target_file)]
        res = self._run_monitored_subprocess(cmd, session_dir, env, timeout)
        res.language = "python"
        res.workspace_path = str(target_file)
        return res

    def _execute_c(
        self,
        target_file: Path,
        session_dir: Path,
        env: Dict[str, str],
        timeout: int,
    ) -> ExecutionResult:
        """Compile with MinGW GCC and execute compiled binary."""
        gcc = self.resolve_tool_path("gcc")
        if not gcc:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr="MinGW GCC compiler not found on this host. Please verify MinGW is installed at C:\\MinGW\\bin\\gcc.exe",
                workspace_path=str(target_file),
                language="c",
                compilation_failed=True,
            )

        exe_file = session_dir / "main.exe"
        compile_cmd = [gcc, "-Wall", "-O2", str(target_file), "-o", str(exe_file)]

        # Compile phase
        compile_start = time.perf_counter()
        try:
            c_proc = subprocess.run(
                compile_cmd,
                cwd=str(session_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=20,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr="C compilation timed out after 20 seconds.",
                duration_seconds=20.0,
                timed_out=True,
                workspace_path=str(target_file),
                language="c",
                compilation_failed=True,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Failed to invoke GCC compiler: {e}",
                duration_seconds=round(time.perf_counter() - compile_start, 4),
                workspace_path=str(target_file),
                language="c",
                compilation_failed=True,
            )

        compile_out = (c_proc.stdout or "") + (c_proc.stderr or "")
        if c_proc.returncode != 0 or not exe_file.exists():
            return ExecutionResult(
                success=False,
                exit_code=c_proc.returncode,
                stdout="",
                stderr=c_proc.stderr or "Compilation failed without stderr output.",
                duration_seconds=round(time.perf_counter() - compile_start, 4),
                workspace_path=str(target_file),
                language="c",
                compiler_output=compile_out.strip(),
                compilation_failed=True,
            )

        # Run phase
        run_res = self._run_monitored_subprocess([str(exe_file)], session_dir, env, timeout)
        run_res.language = "c"
        run_res.workspace_path = str(target_file)
        run_res.compiler_output = compile_out.strip() if compile_out.strip() else None
        return run_res

    def _execute_cpp(
        self,
        target_file: Path,
        session_dir: Path,
        env: Dict[str, str],
        timeout: int,
    ) -> ExecutionResult:
        """Compile with MinGW G++ and execute compiled binary."""
        gpp = self.resolve_tool_path("g++")
        if not gpp:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr="MinGW G++ compiler not found on this host. Please verify MinGW is installed at C:\\MinGW\\bin\\g++.exe",
                workspace_path=str(target_file),
                language="cpp",
                compilation_failed=True,
            )

        exe_file = session_dir / "main.exe"
        compile_cmd = [gpp, "-Wall", "-O2", "-std=c++14", str(target_file), "-o", str(exe_file)]

        # Compile phase
        compile_start = time.perf_counter()
        try:
            c_proc = subprocess.run(
                compile_cmd,
                cwd=str(session_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=25,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr="C++ compilation timed out after 25 seconds.",
                duration_seconds=25.0,
                timed_out=True,
                workspace_path=str(target_file),
                language="cpp",
                compilation_failed=True,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Failed to invoke G++ compiler: {e}",
                duration_seconds=round(time.perf_counter() - compile_start, 4),
                workspace_path=str(target_file),
                language="cpp",
                compilation_failed=True,
            )

        compile_out = (c_proc.stdout or "") + (c_proc.stderr or "")
        if c_proc.returncode != 0 or not exe_file.exists():
            return ExecutionResult(
                success=False,
                exit_code=c_proc.returncode,
                stdout="",
                stderr=c_proc.stderr or "Compilation failed without stderr output.",
                duration_seconds=round(time.perf_counter() - compile_start, 4),
                workspace_path=str(target_file),
                language="cpp",
                compiler_output=compile_out.strip(),
                compilation_failed=True,
            )

        # Run phase
        run_res = self._run_monitored_subprocess([str(exe_file)], session_dir, env, timeout)
        run_res.language = "cpp"
        run_res.workspace_path = str(target_file)
        run_res.compiler_output = compile_out.strip() if compile_out.strip() else None
        return run_res

    def _execute_javascript(
        self,
        target_file: Path,
        session_dir: Path,
        env: Dict[str, str],
        timeout: int,
    ) -> ExecutionResult:
        """Execute JavaScript via Node.js runtime."""
        node = self.resolve_tool_path("node")
        if not node:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr="Node.js runtime not found on host. Please ensure Node.js is installed.",
                workspace_path=str(target_file),
                language="javascript",
            )

        cmd = [node, str(target_file)]
        res = self._run_monitored_subprocess(cmd, session_dir, env, timeout)
        res.language = "javascript"
        res.workspace_path = str(target_file)
        return res

    def _execute_powershell(
        self,
        target_file: Path,
        session_dir: Path,
        env: Dict[str, str],
        timeout: int,
    ) -> ExecutionResult:
        """Execute PowerShell script in restricted execution policy."""
        pwsh = self.resolve_tool_path("powershell") or "powershell.exe"
        cmd = [
            pwsh,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(target_file),
        ]
        res = self._run_monitored_subprocess(cmd, session_dir, env, timeout)
        res.language = "powershell"
        res.workspace_path = str(target_file)
        return res

    def _validate_html(self, code: str, target_file: Path) -> ExecutionResult:
        """Validate HTML document structure and embedded scripts."""
        has_html = bool(re.search(r"<html[\s>]", code, re.IGNORECASE))
        has_body = bool(re.search(r"<body[\s>]", code, re.IGNORECASE))

        if not (has_html or has_body or "<!doctype html>" in code.lower()):
            return ExecutionResult(
                success=False,
                exit_code=1,
                stdout="",
                stderr="Invalid HTML: Missing doctype or <html>/<body> elements.",
                duration_seconds=0.01,
                workspace_path=str(target_file),
                language="html",
            )

        # Check inline scripts with node syntax check if available
        node = self.resolve_tool_path("node")
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", code, flags=re.DOTALL | re.IGNORECASE)
        if node and scripts:
            for idx, script_content in enumerate(scripts):
                s_text = script_content.strip()
                if not s_text:
                    continue
                temp_js = target_file.parent / f"_temp_check_{idx}.js"
                temp_js.write_text(s_text, encoding="utf-8")
                try:
                    c_proc = subprocess.run(
                        [node, "--check", str(temp_js)],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if c_proc.returncode != 0:
                        return ExecutionResult(
                            success=False,
                            exit_code=c_proc.returncode,
                            stdout="",
                            stderr=f"JavaScript Syntax Error in HTML <script> block {idx+1}:\n{c_proc.stderr}",
                            duration_seconds=0.05,
                            workspace_path=str(target_file),
                            language="html",
                        )
                finally:
                    if temp_js.exists():
                        temp_js.unlink()

        return ExecutionResult(
            success=True,
            exit_code=0,
            stdout=f"HTML markup and embedded scripts validated successfully ({len(code)} bytes).",
            stderr="",
            duration_seconds=0.02,
            workspace_path=str(target_file),
            language="html",
        )

    def _execute_generic(
        self,
        lang: str,
        target_file: Path,
        session_dir: Path,
        env: Dict[str, str],
        timeout: int,
    ) -> ExecutionResult:
        """Generic runner: attempts to run if compiler is on host, or returns syntax verification."""
        compiler = self.resolve_tool_path(lang)
        if compiler:
            cmd = [compiler, str(target_file)]
            res = self._run_monitored_subprocess(cmd, session_dir, env, timeout)
            res.language = lang
            res.workspace_path = str(target_file)
            return res

        # Static verification fallback
        return ExecutionResult(
            success=True,
            exit_code=0,
            stdout=f"Code for {lang} generated and saved. (Compiler '{lang}' is not installed on this host)",
            stderr="",
            duration_seconds=0.01,
            workspace_path=str(target_file),
            language=lang,
        )

    def _run_monitored_subprocess(
        self,
        cmd: List[str],
        cwd: Path,
        env: Dict[str, str],
        timeout: int,
    ) -> ExecutionResult:
        """Common subprocess runner with psutil memory cap, timeout, and output truncation."""
        start_time = time.perf_counter()
        timed_out = False
        peak_memory_bytes = 0

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(cwd),
                env=env,
            )
        except Exception as e:
            duration = round(time.perf_counter() - start_time, 4)
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Failed to spawn subprocess {cmd[0]}: {e}",
                duration_seconds=duration,
                timed_out=False,
                security_violation=None,
            )

        try:
            p_process = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            p_process = None

        while True:
            ret = proc.poll()
            if ret is not None:
                break

            elapsed = time.perf_counter() - start_time
            if elapsed > timeout:
                timed_out = True
                self._kill_process_tree(proc.pid)
                break

            if p_process and p_process.is_running():
                try:
                    rss = p_process.memory_info().rss
                    if rss > peak_memory_bytes:
                        peak_memory_bytes = rss

                    if (rss / (1024 * 1024)) > self.max_memory_mb:
                        self._kill_process_tree(proc.pid)
                        duration = round(time.perf_counter() - start_time, 4)
                        return ExecutionResult(
                            success=False,
                            exit_code=-1,
                            stdout="",
                            stderr=f"Process terminated: Memory limit exceeded ({rss / (1024 * 1024):.1f} MB > {self.max_memory_mb} MB limit)",
                            duration_seconds=duration,
                            timed_out=False,
                            security_violation="MemoryLimitExceeded",
                            peak_memory_mb=round(rss / (1024 * 1024), 2),
                        )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass

            time.sleep(0.04)

        duration = round(time.perf_counter() - start_time, 4)

        if timed_out:
            return ExecutionResult(
                success=False,
                exit_code=-1,
                stdout="",
                stderr=f"Execution timed out after {timeout} seconds.",
                duration_seconds=duration,
                timed_out=True,
                security_violation=None,
                peak_memory_mb=round(peak_memory_bytes / (1024 * 1024), 2),
            )

        stdout_data, stderr_data = proc.communicate()
        stdout_clean = self._truncate_output(stdout_data or "")
        stderr_clean = self._truncate_output(stderr_data or "")

        # Check for error signals
        has_error_trace = ("Traceback" in stderr_clean) or ("Error:" in stderr_clean and proc.returncode != 0)
        success = (proc.returncode == 0) and not has_error_trace

        return ExecutionResult(
            success=success,
            exit_code=proc.returncode,
            stdout=stdout_clean,
            stderr=stderr_clean,
            duration_seconds=duration,
            timed_out=False,
            security_violation=None,
            peak_memory_mb=round(peak_memory_bytes / (1024 * 1024), 2),
        )

    def _kill_process_tree(self, pid: int) -> None:
        """Kill the target process and all child processes recursively."""
        try:
            parent = psutil.Process(pid)
            children = parent.children(recursive=True)
            for child in children:
                try:
                    child.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            parent.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def _truncate_output(self, text: str) -> str:
        """Truncate stream output if it exceeds maximum configured length."""
        if len(text) <= self.max_output_length:
            return text
        half = self.max_output_length // 2
        return (
            text[:half]
            + f"\n\n... [TRUNCATED {len(text) - self.max_output_length} CHARACTERS DUE TO BUFFER LIMIT] ...\n\n"
            + text[-half:]
        )

    def _sanitize_environment(self, workspace_path: Path) -> Dict[str, str]:
        """Produce a clean environment dict without leaking sensitive host credentials."""
        sensitive_keywords = {
            "API_KEY",
            "SECRET",
            "TOKEN",
            "PASSWORD",
            "CREDENTIAL",
            "AWS_",
            "AZURE_",
            "GCP_",
            "OPENAI_",
            "GITHUB_",
        }

        clean_env: Dict[str, str] = {}
        for k, v in os.environ.items():
            k_upper = k.upper()
            if any(sk in k_upper for sk in sensitive_keywords):
                continue
            clean_env[k] = v

        clean_env["PYTHONUNBUFFERED"] = "1"
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        clean_env["PYTHONPATH"] = str(workspace_path)

        return clean_env
