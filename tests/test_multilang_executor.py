"""Unit tests for Universal Multi-Language Code Executor.

Verifies execution and error capture across:
1. Python (AST validation + execution)
2. C (MinGW GCC compilation + execution)
3. C++ (MinGW G++ compilation + execution)
4. JavaScript (Node.js runtime)
5. PowerShell (Windows PowerShell)
6. HTML structure and syntax validation
7. Compilation error diagnostics capture
"""

import pytest

from backend.tools.code_executor import CodeExecutor


@pytest.fixture
def executor(tmp_path):
    return CodeExecutor(workspace_dir=tmp_path / "workspace")


def test_1_python_execution(executor):
    """Test Python execution with standard library arithmetic."""
    code = "import math\nprint(f'PI_ROUND={round(math.pi, 2)}')"
    res = executor.execute(code, language="python")
    assert res.success is True
    assert res.exit_code == 0
    assert "PI_ROUND=3.14" in res.stdout


def test_2_c_compilation_and_execution(executor):
    """Test C compilation via MinGW GCC and binary execution."""
    c_code = """
#include <stdio.h>
int main() {
    int a = 12, b = 5;
    printf("C_SUM=%d\\n", a + b);
    return 0;
}
"""
    res = executor.execute(c_code, language="c")
    assert res.success is True
    assert res.exit_code == 0
    assert "C_SUM=17" in res.stdout
    assert res.language == "c"


def test_3_cpp_compilation_and_execution(executor):
    """Test C++ compilation via MinGW G++ and binary execution."""
    cpp_code = """
#include <iostream>
#include <vector>
#include <numeric>

int main() {
    std::vector<int> nums = {2, 4, 6, 8};
    int total = std::accumulate(nums.begin(), nums.end(), 0);
    std::cout << "CPP_TOTAL=" << total << std::endl;
    return 0;
}
"""
    res = executor.execute(cpp_code, language="cpp")
    assert res.success is True
    assert res.exit_code == 0
    assert "CPP_TOTAL=20" in res.stdout
    assert res.language == "cpp"


def test_4_javascript_node_execution(executor):
    """Test JavaScript execution via Node.js runtime."""
    js_code = """
const items = [1, 2, 3, 4];
const squared = items.map(x => x * x);
console.log("NODE_SQUARED=" + squared.join(","));
"""
    res = executor.execute(js_code, language="javascript")
    assert res.success is True
    assert res.exit_code == 0
    assert "NODE_SQUARED=1,4,9,16" in res.stdout


def test_5_powershell_execution(executor):
    """Test PowerShell execution."""
    ps_code = "$res = 15 * 4; Write-Host \"PS_RES=$res\""
    res = executor.execute(ps_code, language="powershell")
    assert res.success is True
    assert res.exit_code == 0
    assert "PS_RES=60" in res.stdout


def test_6_c_compilation_error_capture(executor):
    """Verify compiler diagnostics are captured when C code has syntax errors."""
    broken_c = """
#include <stdio.h>
int main() {
    undeclared_func_call();
    return 0
}
"""
    res = executor.execute(broken_c, language="c")
    assert res.success is False
    assert res.compilation_failed is True
    assert res.compiler_output is not None
    assert "error" in res.compiler_output.lower() or "error" in res.stderr.lower()


def test_7_cpp_compilation_error_capture(executor):
    """Verify compiler diagnostics are captured when C++ code has syntax errors."""
    broken_cpp = """
#include <iostream>
int main() {
    std::cout << undeclared_identifier << std::endl;
    return 0;
}
"""
    res = executor.execute(broken_cpp, language="cpp")
    assert res.success is False
    assert res.compilation_failed is True
    assert res.compiler_output is not None
    assert "undeclared_identifier" in res.compiler_output


def test_8_html_validation(executor):
    """Verify HTML markup and script validation."""
    valid_html = """<!DOCTYPE html>
<html>
<head><title>Test Page</title></head>
<body><h1>Hello World</h1>
<script>
const x = 10;
console.log(x);
</script>
</body>
</html>"""
    res = executor.execute(valid_html, language="html")
    assert res.success is True
    assert "HTML markup and embedded scripts validated" in res.stdout
