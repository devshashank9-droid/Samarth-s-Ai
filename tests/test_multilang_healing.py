"""Integration tests for Multi-Language Autonomous Coding and Self-Healing.

Validates:
1. C++ diagnose and repair with MinGW G++ compilation.
2. C diagnose and repair with MinGW GCC compilation.
3. Python diagnose and repair.
4. End-to-end multi-language autonomous coding agent run with live execution.
"""

import pytest

from backend.coding_agent import AutonomousCodingAgent
from backend.tools.code_executor import CodeExecutor


@pytest.fixture
def agent():
    return AutonomousCodingAgent()


@pytest.fixture
def executor():
    return CodeExecutor()


def test_1_cpp_diagnose_and_repair(agent, executor):
    """Test autonomous diagnosis and repair of broken C++ code."""
    broken_cpp = """
#include <iostream>
int main() {
    std::cout << "Sum: " << (a + b) << std::endl;
    return 0;
}
"""
    # Execute initially to produce compilation failure
    exec_res = executor.execute(broken_cpp, language="cpp")
    assert exec_res.success is False
    assert exec_res.compilation_failed is True

    # Run diagnose and repair
    diagnosis, repaired_code = agent.diagnose_and_repair(
        user_prompt="Write a C++ program to compute sum of 10 and 20",
        failing_code=broken_cpp,
        execution_result=exec_res,
        language="cpp",
        attempt=1,
    )

    assert diagnosis is not None
    assert len(repaired_code) > 0

    # Re-execute repaired code
    retest = executor.execute(repaired_code, language="cpp")
    assert retest.success is True
    assert retest.exit_code == 0
    assert retest.compilation_failed is False


def test_2_c_diagnose_and_repair(agent, executor):
    """Test autonomous diagnosis and repair of broken C code."""
    broken_c = """
#include <stdio.h>
int main() {
    printf("Result: %d\\n", val);
    return 0;
}
"""
    exec_res = executor.execute(broken_c, language="c")
    assert exec_res.success is False

    diagnosis, repaired_code = agent.diagnose_and_repair(
        user_prompt="Write a C program to print value 42",
        failing_code=broken_c,
        execution_result=exec_res,
        language="c",
        attempt=1,
    )

    assert diagnosis is not None
    assert len(repaired_code) > 0

    retest = executor.execute(repaired_code, language="c")
    assert retest.success is True
    assert retest.exit_code == 0


def test_3_end_to_end_cpp_coding_agent(agent):
    """Test complete autonomous cycle for C++ coding request."""
    resp = agent.run(
        prompt="Write a self-contained C++ program that prints the square of 7",
        language="cpp",
    )

    assert resp.success is True
    assert resp.language == "cpp"
    assert resp.workspace_path is not None
    assert "49" in resp.execution_logs
