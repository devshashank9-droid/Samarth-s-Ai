"""Pytest test suite for Autonomous Coding Agent V1 subsystem.

Validates:
1. Sandboxed execution success on a computational script (e.g. prime generator).
2. Subprocess timeout enforcement on infinite loops.
3. AST-level static security blocking of hazardous operations.
4. Typed configuration and Model Registry capability resolution.
5. Code extractor parsing from markdown code blocks.
6. Error diagnosis and self-healing repair loop on a deliberately broken script.
7. End-to-end multi-stage autonomous coding agent execution.
"""

import pytest

from backend.coding_agent import AutonomousCodingAgent, extract_python_code
from backend.config.loader import WorkbenchConfig, get_config
from backend.models.ollama_client import OllamaClient
from backend.models.registry import ModelRegistry, ModelSpec, get_default_registry
from backend.tools.code_executor import ASTSecurityValidator, CodeExecutor, ExecutionResult


@pytest.fixture
def executor(tmp_path):
    """Fixture providing a fresh CodeExecutor instance with an isolated workspace."""
    return CodeExecutor(workspace_dir=str(tmp_path / "workspace"))


@pytest.fixture
def agent(executor):
    """Fixture providing an AutonomousCodingAgent wired to the test executor."""
    return AutonomousCodingAgent(executor=executor)


def test_code_executor_prime_success(executor):
    """Test 1: Sandboxed execution success on a prime number generator script."""
    prime_code = """
def find_primes(limit: int):
    primes = []
    for num in range(2, limit + 1):
        is_prime = True
        for i in range(2, int(num ** 0.5) + 1):
            if num % i == 0:
                is_prime = False
                break
        if is_prime:
            primes.append(num)
    return primes

if __name__ == "__main__":
    result = find_primes(20)
    print("PRIMES:", result)
"""
    result = executor.execute(prime_code, filename="primes.py")

    assert result.success is True
    assert result.exit_code == 0
    assert "PRIMES: [2, 3, 5, 7, 11, 13, 17, 19]" in result.stdout
    assert result.timed_out is False
    assert result.security_violation is None
    assert result.duration_seconds > 0.0


def test_code_executor_timeout(executor):
    """Test 2: Sandboxed execution timeout enforcement kills hanging process."""
    infinite_loop_code = """
import time

while True:
    time.sleep(0.05)
"""
    # Enforce a strict 1-second timeout
    result = executor.execute(infinite_loop_code, filename="infinite.py", custom_timeout=1)

    assert result.success is False
    assert result.timed_out is True
    assert result.exit_code == -1
    assert "timed out" in result.stderr.lower()


def test_ast_security_blocking(executor):
    """Test 3: AST security validator detects and halts hazardous operations."""
    # Blocked imports
    socket_code = "import socket\ns = socket.socket()"
    res1 = executor.execute(socket_code)
    assert res1.success is False
    assert res1.exit_code == -1
    assert "socket" in res1.security_violation.lower()

    # Blocked subprocess import
    subproc_code = "import subprocess\nsubprocess.run(['dir'])"
    res2 = executor.execute(subproc_code)
    assert res2.success is False
    assert "subprocess" in res2.security_violation.lower()

    # Blocked built-ins (eval / exec)
    eval_code = "x = eval('2 + 2')"
    res3 = executor.execute(eval_code)
    assert res3.success is False
    assert "eval" in res3.security_violation.lower()

    # Blocked os.system call
    os_sys_code = "import os\nos.system('echo dangerous')"
    res4 = executor.execute(os_sys_code)
    assert res4.success is False
    assert "os.system" in res4.security_violation.lower()

    # Blocked ctypes
    ctypes_code = "from ctypes import c_int"
    res5 = executor.execute(ctypes_code)
    assert res5.success is False
    assert "ctypes" in res5.security_violation.lower()


def test_config_loader_and_registry():
    """Test 4: Configuration loader and Model Registry capability resolution."""
    config = get_config(reload=True)
    assert isinstance(config, WorkbenchConfig)
    assert config.ollama.host == "http://localhost:11434"
    assert config.models.coding in ["llama3.2:latest", "qwen2.5-coder:latest"]
    assert config.sandbox.timeout_seconds == 30

    registry = get_default_registry(reload=True)
    assert registry.get_coding_model() in ["llama3.2:latest", "qwen2.5-coder:latest"]
    assert registry.get_router_model() == "llama3.2:latest"
    assert registry.get_reasoning_model() in ["llama3.1:latest", "llama3.2:latest"]

    # Capability lookup
    assert registry.get_model_for_capability("python") in ["llama3.2:latest", "qwen2.5-coder:latest"]
    assert registry.get_model_for_capability("classification") == "llama3.2:latest"
    assert registry.get_model_for_capability("planning") in ["llama3.1:latest", "llama3.2:latest"]

    # Missing capability should raise KeyError
    with pytest.raises(KeyError):
        registry.get_model_for_capability("quantum_teleportation")


def test_code_extractor_helper():
    """Test 5: Helper function correctly extracts code from markdown code fences."""
    raw_markdown = """
Here is the requested solution:
```python
def add(a, b):
    return a + b

print(add(2, 3))
```
Hope this helps!
"""
    extracted = extract_python_code(raw_markdown)
    assert "def add(a, b):" in extracted
    assert "print(add(2, 3))" in extracted
    assert "Here is the requested solution" not in extracted


def test_self_healing_repair_loop_with_model(agent, executor):
    """Test 6: Self-healing loop successfully repairs a deliberately broken script."""
    broken_code = """
def calculate_ratio(total: int, count: int) -> float:
    # Deliberate division by zero error
    return total / count

if __name__ == "__main__":
    items = 100
    divisor = 0
    ratio = calculate_ratio(items, divisor)
    print("Ratio calculated:", ratio)
"""

    # 1. First execution should fail
    first_result = executor.execute(broken_code, filename="broken.py")
    assert first_result.success is False
    assert "ZeroDivisionError" in first_result.stderr

    # 2. Call diagnose_and_repair to test self-healing repair logic
    task_prompt = "Calculate ratio safely. If divisor is 0, return 0.0 and print 'Ratio calculated: 0.0'."
    diagnosis, repaired_code = agent.diagnose_and_repair(
        user_prompt=task_prompt,
        failing_code=broken_code,
        execution_result=first_result,
        attempt=1,
    )

    assert diagnosis is not None
    assert len(diagnosis) > 0
    assert len(repaired_code) > 0

    # 3. Execute the repaired code in the sandbox
    repaired_result = executor.execute(repaired_code, filename="repaired.py")
    assert repaired_result.success is True
    assert repaired_result.exit_code == 0
    assert "Ratio calculated:" in repaired_result.stdout


def test_end_to_end_coding_agent(agent):
    """Test 7: End-to-end multi-stage autonomous coding agent run on algorithmic task."""
    task = (
        "Write a Python function to compute the 10th Fibonacci number where F(0)=0, F(1)=1. "
        "At the end of the script, call the function for n=10 and output: print(f'FIBONACCI_10: {result}')"
    )

    # Use default fast VRAM models for fast execution
    response = agent.run(task, max_retries=2)

    assert response.success is True
    assert response.plan != ""
    assert ("FIBONACCI_10: 55" in response.execution_logs or "55" in response.execution_logs)
    assert response.total_duration_seconds > 0.0
    assert "PASSED" in response.verification_report
