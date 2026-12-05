"""Autonomous Multi-Language Coding Agent for Samarth's AI Workbench.

Implements the multi-stage autonomous coding loop across multiple languages (Python, C, C++, JavaScript, PowerShell, HTML):
1. Detect & Plan: Analyze user prompt and synthesize language-specific architectural plan.
2. Generate: Produce clean, production-grade, self-contained code.
3. Execute Live: Run code inside the hardened universal sandbox.
4. Evaluate & Self-Heal: Diagnoses compiler errors and runtime failures, generates root-cause fixes,
   and re-executes iteratively until passing.
5. Finalize & Remember: Return audit report and log script path in persistent FileMemoryStore.
"""

from __future__ import annotations

import logging
import re
import textwrap
import time
from typing import Callable, List, Optional

from pydantic import BaseModel, Field

from backend.config.loader import WorkbenchConfig, get_config
from backend.memory.file_memory import FileMemoryStore
from backend.models.ollama_client import OllamaClient, OllamaClientError
from backend.models.registry import ModelRegistry, get_default_registry
from backend.tools.code_executor import CodeExecutor, ExecutionResult

logger = logging.getLogger(__name__)


class CodingIteration(BaseModel):
    """Snapshot of a single generation/repair cycle."""

    iteration_number: int = Field(..., description="Cycle number (0 for initial generation, 1+ for repairs)")
    code: str = Field(..., description="The source code tested in this cycle")
    execution_result: ExecutionResult = Field(..., description="Execution outcome from the sandbox")
    diagnosis: Optional[str] = Field(default=None, description="Root cause diagnosis if repair was required")


class CodingAgentResponse(BaseModel):
    """Complete structured response of the Autonomous Coding Agent."""

    prompt: str = Field(..., description="Original user prompt or task specification")
    success: bool = Field(..., description="Whether a working, verified solution was produced")
    plan: str = Field(..., description="Architecture and implementation plan synthesized for the task")
    final_code: str = Field(..., description="The final code produced by the agent")
    iterations: List[CodingIteration] = Field(
        default_factory=list,
        description="Audit trail of all generation and self-healing cycles",
    )
    total_retries: int = Field(default=0, description="Total repair iterations performed")
    total_duration_seconds: float = Field(default=0.0, description="Total execution wall-clock time in seconds")
    verification_report: str = Field(..., description="Human-readable verification summary")
    execution_logs: str = Field(default="", description="Consolidated stdout and stderr from final execution")
    workspace_path: Optional[str] = Field(
        default=None,
        description="Filesystem path where final verified script is saved",
    )
    language: str = Field(default="python", description="Programming language executed")


def extract_code(raw_text: str, language: Optional[str] = None) -> str:
    """Extract clean source code from markdown code fences or raw LLM output."""
    if not raw_text:
        return ""

    extracted = ""
    # Priority 1: Match fence for specific requested language
    if language:
        lang_tags = [language.lower()]
        if language.lower() in ("cpp", "c++"):
            lang_tags = ["cpp", "c\\+\\+", "cplusplus"]
        elif language.lower() in ("js", "javascript"):
            lang_tags = ["javascript", "js", "node"]
        elif language.lower() in ("py", "python"):
            lang_tags = ["python", "py"]
        elif language.lower() in ("ps1", "powershell"):
            lang_tags = ["powershell", "ps1", "ps"]

        pattern = rf"```(?:{'|'.join(lang_tags)})\s*\n(.*?)```"
        matches = re.findall(pattern, raw_text, re.DOTALL | re.IGNORECASE)
        if matches:
            extracted = matches[0] if len(matches) == 1 else "\n\n".join(m.strip() for m in matches if m.strip())

    # Priority 2: Generic language fence matching
    if not extracted:
        pattern = r"```(?:python|py|cpp|c\+\+|c|javascript|js|node|html|powershell|ps1|bash|sh|json|css)?\s*\n(.*?)```"
        matches = re.findall(pattern, raw_text, re.DOTALL | re.IGNORECASE)
        if matches:
            extracted = matches[0] if len(matches) == 1 else "\n\n".join(m.strip() for m in matches if m.strip())

    # Priority 3: Fallback generic fence
    if not extracted:
        generic_pattern = r"```\s*\n(.*?)```"
        generic_matches = re.findall(generic_pattern, raw_text, re.DOTALL)
        if generic_matches:
            extracted = generic_matches[0] if len(generic_matches) == 1 else "\n\n".join(m.strip() for m in generic_matches if m.strip())

    if not extracted:
        extracted = raw_text

    return textwrap.dedent(extracted).strip()


# Backwards compatibility alias
extract_python_code = extract_code


class AutonomousCodingAgent:
    """Orchestrates multi-language planning, generation, live execution, and self-healing."""

    def __init__(
        self,
        config: Optional[WorkbenchConfig] = None,
        ollama_client: Optional[OllamaClient] = None,
        registry: Optional[ModelRegistry] = None,
        executor: Optional[CodeExecutor] = None,
        file_memory: Optional[FileMemoryStore] = None,
    ) -> None:
        self.config = config or get_config()
        self.ollama = ollama_client or OllamaClient()
        self.registry = registry or get_default_registry()
        self.executor = executor or CodeExecutor()
        self.file_memory = file_memory or FileMemoryStore()

    def detect_language(self, prompt: str, target_path: Optional[str] = None) -> str:
        """Heuristically identify the requested programming language."""
        if target_path:
            norm = self.executor.normalize_language(None, filename=target_path)
            if norm != "python" or target_path.lower().endswith(".py"):
                return norm

        p = prompt.lower()
        if any(w in p for w in ("c++", "cpp", "cplusplus")):
            return "cpp"
        if re.search(r"\b(in c language|c program|c script|in c\b)\b", p) or "in c," in p:
            return "c"
        if any(w in p for w in ("javascript", "node.js", "nodejs", "node js", "js script", "in js")):
            return "javascript"
        if any(w in p for w in ("typescript", "in ts")):
            return "typescript"
        if any(w in p for w in ("powershell", "ps1", "windows script")):
            return "powershell"
        if any(w in p for w in ("html", "web page", "login page", "website", "css")):
            return "html"
        if any(w in p for w in ("bash", "shell script")):
            return "bash"
        if any(w in p for w in ("java", "in java")):
            return "java"
        if any(w in p for w in ("rust", "in rust")):
            return "rust"
        if any(w in p for w in ("golang", "go program", "in go")):
            return "go"

        return "python"

    def plan(
        self,
        user_prompt: str,
        language: str = "python",
        model_override: Optional[str] = None,
    ) -> str:
        """Stage 1: Synthesize an implementation plan tailored to the target language."""
        target_model = model_override or self.registry.get_reasoning_model()
        logger.info("Stage 1: Generating %s plan using %s", language, target_model)

        system_prompt = (
            f"You are an expert systems software architect for Samarth's AI specializing in {language.upper()}.\n"
            f"Analyze the given user task and produce a concise, structured implementation plan in {language}.\n"
            "The solution must be a single, self-contained, complete script. Do NOT split into multiple separate files or import local modules.\n"
            "Specify requirements, function signatures, edge cases, standard library components, "
            "and execution constraints. Keep the plan clear, actionable, and technical."
        )

        try:
            plan = self.ollama.chat(
                model=target_model,
                messages=[{"role": "user", "content": f"Task:\n{user_prompt}\n\nPlease create an implementation plan in {language}."}],
                system=system_prompt,
                temperature=self.config.agent.reasoning_temperature,
                options={"num_ctx": 2048, "num_predict": 250, "num_thread": 6},
                keep_alive="1h",
            )
            return plan.strip()
        except OllamaClientError as err:
            coding_fallback = self.registry.get_coding_model()
            if target_model != coding_fallback:
                logger.warning("Planning model %s failed (%s). Falling back to %s", target_model, err, coding_fallback)
                plan = self.ollama.chat(
                    model=coding_fallback,
                    messages=[{"role": "user", "content": f"Task:\n{user_prompt}\n\nPlease create an implementation plan in {language}."}],
                    system=system_prompt,
                    temperature=self.config.agent.reasoning_temperature,
                    options={"num_ctx": 2048, "num_predict": 250, "num_thread": 6},
                    keep_alive="1h",
                )
                return plan.strip()
            raise

    def generate_code(
        self,
        user_prompt: str,
        plan: str,
        language: str = "python",
        model_override: Optional[str] = None,
    ) -> str:
        """Stage 2: Generate modular code in the designated language."""
        target_model = model_override or self.registry.get_coding_model()
        logger.info("Stage 2: Generating %s code using %s", language, target_model)

        lang_rules = {
            "python": (
                "Rules for Python:\n"
                "1. Output valid, complete, strictly SELF-CONTAINED Python code enclosed in a ```python ... ``` markdown block.\n"
                "2. ALL functions, classes, and logic must be defined directly in this script. Do NOT import non-standard or separate local files (like `import helper` or `import mymodule`).\n"
                "3. Do NOT import 'socket', 'subprocess', 'requests', or 'urllib'.\n"
                "4. Do NOT call 'eval', 'exec', or 'os.system'. Use standard library modules.\n"
                "5. You MUST include an executable entrypoint (`if __name__ == '__main__':`) that actually calls the function and prints the required output to stdout."
            ),
            "c": (
                "Rules for C:\n"
                "1. Output valid, complete C code enclosed in a ```c ... ``` block.\n"
                "2. Include necessary headers (e.g. <stdio.h>, <stdlib.h>, <string.h>, <math.h>).\n"
                "3. Ensure `int main()` is fully implemented, self-contained, prints output, and returns 0.\n"
                "4. Strict memory management with zero compilation warnings."
            ),
            "cpp": (
                "Rules for C++:\n"
                "1. Output valid, modern C++14 code enclosed in a ```cpp ... ``` block.\n"
                "2. Include necessary headers (e.g. <iostream>, <vector>, <string>, <algorithm>, <numeric>).\n"
                "3. Implement a complete, runnable `int main()` that tests the logic and outputs results to `std::cout`.\n"
                "4. No external library dependencies; use standard library only."
            ),
            "javascript": (
                "Rules for JavaScript (Node.js):\n"
                "1. Output valid, complete JavaScript code enclosed in a ```javascript ... ``` block.\n"
                "2. Use modern CommonJS or standard JS compatible with Node.js.\n"
                "3. Include executable driver code that runs and logs test results via `console.log()`.\n"
                "4. Do NOT require external npm packages; use Node.js built-ins."
            ),
            "powershell": (
                "Rules for PowerShell:\n"
                "1. Output valid PowerShell code enclosed in a ```powershell ... ``` block.\n"
                "2. Include test cases that display outputs using Write-Host or Write-Output."
            ),
            "html": (
                "Rules for HTML:\n"
                "1. Output a complete, self-contained HTML5 file enclosed in a ```html ... ``` block.\n"
                "2. Include <!DOCTYPE html>, <html>, <head>, <style>, and <body>.\n"
                "3. Include interactive JavaScript inside <script> tags."
            ),
        }

        specific_rules = lang_rules.get(language, f"Output complete, runnable {language} code enclosed in a ```{language} ... ``` block.")

        system_prompt = (
            f"You are an expert {language.upper()} systems engineer for Samarth's AI.\n"
            f"Write production-grade, self-contained, robust {language} code implementing the given plan.\n"
            "Never use placeholders, 'TODO', or ellipsis (...).\n"
            f"{specific_rules}"
        )

        prompt = (
            f"User Task:\n{user_prompt}\n\n"
            f"Architectural Plan:\n{plan}\n\n"
            f"Please generate the complete, production-ready {language} script."
        )

        raw_response = self.ollama.chat(
            model=target_model,
            messages=[{"role": "user", "content": prompt}],
            system=system_prompt,
            temperature=self.config.agent.coding_temperature,
            options={"num_ctx": 2048, "num_predict": 512, "num_thread": 6},
            keep_alive="1h",
        )

        extracted = extract_code(raw_response, language=language)
        return extracted or raw_response.strip()

    def diagnose_and_repair(
        self,
        user_prompt: str,
        failing_code: str,
        execution_result: ExecutionResult,
        language: str = "python",
        attempt: int = 1,
        model_override: Optional[str] = None,
    ) -> tuple[str, str]:
        """Stage 4: Analyze failure, diagnose root cause, and generate repaired code.

        Returns:
            Tuple of (diagnosis, repaired_code)
        """
        target_model = model_override or self.registry.get_coding_model()
        logger.info("Stage 4: Diagnosing and repairing %s code (Attempt %d) using %s", language, attempt, target_model)

        error_summary = []
        if execution_result.compilation_failed:
            error_summary.append(f"Compilation Failed (Compiler Diagnostics):\n{execution_result.compiler_output or execution_result.stderr}")
        if execution_result.security_violation:
            error_summary.append(f"Security Policy Violation: {execution_result.security_violation}")
        if execution_result.timed_out:
            error_summary.append("Timeout Error: Script exceeded execution time limit.")
        if execution_result.stderr and not execution_result.compilation_failed:
            error_summary.append(f"Standard Error:\n{execution_result.stderr}")
        if execution_result.stdout and not execution_result.success:
            error_summary.append(f"Standard Output Prior to Failure:\n{execution_result.stdout}")

        full_error_trace = "\n\n".join(error_summary) if error_summary else f"Execution failed with exit code {execution_result.exit_code}."

        system_prompt = (
            f"You are an expert {language.upper()} debugging and repair specialist for Samarth's AI.\n"
            f"The previous {language} code failed during sandboxed compilation or execution.\n"
            "Analyze the failing code and the exact error trace.\n"
            "1. Identify the root cause (e.g. missing header, type mismatch, syntax error, runtime exception).\n"
            "2. Provide a brief 1-line explanation of the fix.\n"
            f"3. Provide the full, repaired, working {language} code inside a ```{language} ... ``` block.\n"
            "Ensure the script is completely self-contained with all functions defined directly in the file (no external local module imports).\n"
            "Do NOT include placeholders or partial snippets. Output the complete runnable script."
        )

        clean_failing_code = textwrap.dedent(failing_code).strip()
        repair_prompt = (
            f"Original Task:\n{user_prompt}\n\n"
            f"Failing Code ({language}):\n```{language}\n{clean_failing_code}\n```\n\n"
            f"Error Diagnostics / Compiler Trace:\n{full_error_trace}\n\n"
            f"Please diagnose the root cause and provide the repaired {language} script."
        )

        response = self.ollama.chat(
            model=target_model,
            messages=[{"role": "user", "content": repair_prompt}],
            system=system_prompt,
            temperature=self.config.agent.coding_temperature,
            options={"num_ctx": 2048, "num_predict": 512, "num_thread": 6},
            keep_alive="1h",
        )

        repaired_code = extract_code(response, language=language)
        if not repaired_code:
            repaired_code = failing_code

        clean_diagnosis = re.sub(rf"```(?:{language})?.*?```", "", response, flags=re.DOTALL).strip()
        if not clean_diagnosis:
            clean_diagnosis = f"Repaired {language} code to resolve error: {full_error_trace[:200]}"

        return clean_diagnosis, repaired_code

    def run(
        self,
        prompt: str,
        session_id: Optional[str] = None,
        language: Optional[str] = None,
        target_path: Optional[str] = None,
        max_retries: Optional[int] = None,
        planning_model: Optional[str] = None,
        coding_model: Optional[str] = None,
        status_callback: Optional[Callable[[str, dict], None]] = None,
    ) -> CodingAgentResponse:
        """Execute the full autonomous multi-language coding and self-healing lifecycle.

        Args:
            prompt: Description of the programming task.
            session_id: Optional session identifier.
            language: Optional programming language override (c, cpp, python, javascript, etc.).
            target_path: Optional target file path (e.g. app.cpp, index.html).
            max_retries: Maximum self-healing repair attempts.
            planning_model: Model override for Stage 1.
            coding_model: Model override for Stage 2 & 4.
            status_callback: Callback(event_type, metadata_dict) for live progress updates.

        Returns:
            CodingAgentResponse with final code, verification report, and memory tracking.
        """
        overall_start = time.perf_counter()
        retries_limit = max_retries if max_retries is not None else self.config.agent.max_retries
        iterations: List[CodingIteration] = []

        # Detect target language and filename
        lang = self.executor.normalize_language(language) if language else self.detect_language(prompt, target_path)
        target_filename = Path(target_path).name if target_path else self.executor.get_default_filename(lang)

        # Stage 1: Plan
        if status_callback:
            status_callback("planning", {"language": lang, "filename": target_filename})
        plan = self.plan(prompt, language=lang, model_override=planning_model)

        # Stage 2: Generate Initial Code
        if status_callback:
            status_callback("generating", {"language": lang, "filename": target_filename})
        current_code = self.generate_code(prompt, plan, language=lang, model_override=coding_model)

        # Stage 3: Execute initial code live
        if status_callback:
            status_callback("executing", {"language": lang, "iteration": 0, "filename": target_filename})
        exec_result = self.executor.execute(
            code=current_code,
            filename=target_filename,
            session_id=session_id,
            language=lang,
        )
        iteration_0 = CodingIteration(
            iteration_number=0,
            code=current_code,
            execution_result=exec_result,
            diagnosis=None,
        )
        iterations.append(iteration_0)

        # Stage 4: Autonomous Evaluate and Self-Heal Loop
        current_retry = 0
        while not exec_result.success and current_retry < retries_limit:
            current_retry += 1
            err_peek = exec_result.stderr[:120].strip() or (exec_result.compiler_output or "")[:120].strip()
            logger.warning(
                "Execution failed (%s). Initiating self-healing iteration %d/%d: %s",
                lang,
                current_retry,
                retries_limit,
                err_peek,
            )

            if status_callback:
                status_callback("repairing", {
                    "language": lang,
                    "iteration": current_retry,
                    "error": err_peek,
                })

            diagnosis, repaired_code = self.diagnose_and_repair(
                user_prompt=prompt,
                failing_code=current_code,
                execution_result=exec_result,
                language=lang,
                attempt=current_retry,
                model_override=coding_model,
            )

            current_code = repaired_code

            if status_callback:
                status_callback("re-executing", {"language": lang, "iteration": current_retry})

            exec_result = self.executor.execute(
                code=current_code,
                filename=target_filename,
                session_id=session_id,
                language=lang,
            )

            iteration = CodingIteration(
                iteration_number=current_retry,
                code=current_code,
                execution_result=exec_result,
                diagnosis=diagnosis,
            )
            iterations.append(iteration)

            if exec_result.success:
                logger.info("Self-healing succeeded for %s on retry attempt %d!", lang, current_retry)
                if status_callback:
                    status_callback("success", {"language": lang, "iteration": current_retry})
                break

        overall_duration = round(time.perf_counter() - overall_start, 4)

        # Stage 5: Final Output, Verification Report & File Memory Logging
        verification_report = self._build_verification_report(
            success=exec_result.success,
            iterations=iterations,
            total_retries=current_retry,
            duration=overall_duration,
            final_result=exec_result,
            language=lang,
        )

        consolidated_logs = f"=== STDOUT ===\n{exec_result.stdout}\n\n=== STDERR ===\n{exec_result.stderr}".strip()

        # Remember file location in SQLite memory store
        if exec_result.workspace_path and self.file_memory:
            self.file_memory.record_file(
                file_path=exec_result.workspace_path,
                language=lang,
                action="SAVED_SCRIPT",
                purpose=f"Generated script for task: {prompt[:70]}",
                session_id=session_id,
            )

        return CodingAgentResponse(
            prompt=prompt,
            success=exec_result.success,
            plan=plan,
            final_code=current_code,
            iterations=iterations,
            total_retries=current_retry,
            total_duration_seconds=overall_duration,
            verification_report=verification_report,
            execution_logs=consolidated_logs,
            workspace_path=exec_result.workspace_path,
            language=lang,
        )

    def _build_verification_report(
        self,
        success: bool,
        iterations: List[CodingIteration],
        total_retries: int,
        duration: float,
        final_result: ExecutionResult,
        language: str,
    ) -> str:
        """Construct a structured human-readable verification summary."""
        status_line = "PASSED" if success else "FAILED"
        report_lines = [
            f"Autonomous {language.upper()} Coding Agent Verification Report",
            f"===========================================================",
            f"Language             : {language.upper()}",
            f"Overall Status       : {status_line}",
            f"Total Cycles         : {len(iterations)} (Initial + {total_retries} repairs)",
            f"Total Duration       : {duration:.2f}s",
            f"Final Return Code    : {final_result.exit_code}",
            f"Peak Memory Consumed : {final_result.peak_memory_mb or 0.0:.2f} MB",
            f"Workspace Script Path: {final_result.workspace_path or 'N/A'}",
            "",
            "Cycle History:",
        ]

        for it in iterations:
            r = it.execution_result
            r_status = "SUCCESS" if r.success else "FAILED"
            line = f"  - Iteration {it.iteration_number}: {r_status} (exit code: {r.exit_code}, duration: {r.duration_seconds:.2f}s)"
            if r.compilation_failed:
                line += " [Compilation Error]"
            elif r.security_violation:
                line += f" [Security Violation: {r.security_violation}]"
            elif r.timed_out:
                line += " [Timed Out]"
            report_lines.append(line)
            if it.diagnosis:
                report_lines.append(f"    Diagnosis: {it.diagnosis[:160]}...")

        if not success:
            report_lines.append("")
            report_lines.append("Failure Analysis:")
            if final_result.compiler_output:
                report_lines.append(f"  Compiler: {final_result.compiler_output.strip()[:300]}")
            elif final_result.stderr:
                report_lines.append(f"  Runtime: {final_result.stderr.strip()[:300]}")

        return "\n".join(report_lines)
