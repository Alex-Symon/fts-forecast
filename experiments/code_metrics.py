"""Метрики коду до і після реінжинірингу, однаковим методом для обох версій.

Запуск: pip install radon pylint bandit && python experiments/code_metrics.py
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

from radon.complexity import cc_visit
from radon.visitors import Class, Function

ROOT = Path(__file__).resolve().parents[1]


def functions(path):
    """Довжина кожної функції: повна і без рядків вкладених функцій."""
    result = []

    def visit(node):
        nested = 0
        for child in ast.iter_child_nodes(node):
            nested += visit(child)
        if isinstance(node, ast.FunctionDef):
            total = node.end_lineno - node.lineno + 1
            result.append((node.name, total, total - nested))
            return total
        return nested

    visit(ast.parse(path.read_text(encoding="utf-8")))
    return result


def complexities(path):
    """Цикломатична складність функцій і методів разом із вкладеними."""
    found = []

    def collect(block):
        if isinstance(block, Class):
            for method in block.methods:
                collect(method)
        elif isinstance(block, Function):
            found.append(block.complexity)
            for closure in block.closures:
                collect(closure)

    for block in cc_visit(path.read_text(encoding="utf-8")):
        if not (isinstance(block, Function) and block.is_method):
            collect(block)
    return found


def run(*command):
    """Запустити аналізатор і повернути його вивід."""
    done = subprocess.run(
        [sys.executable, "-m", *command], cwd=ROOT, capture_output=True, text=True
    )
    return done.stdout


def measure(files):
    """Усі показники для набору файлів."""
    lengths = [item for path in files for item in functions(path)]
    branching = [value for path in files for value in complexities(path)]
    names = [str(path) for path in files]
    score = run("pylint", "--disable=import-error", "--persistent=n", *names)
    issues = json.loads(run("bandit", "-q", "-f", "json", *names))["results"]
    return {
        "files": len(files),
        "lines": sum(len(p.read_text(encoding="utf-8").splitlines()) for p in files),
        "functions": len(lengths),
        "longest_function": max(total for _, total, _ in lengths),
        "mean_function": round(sum(own for *_, own in lengths) / len(lengths), 1),
        "mean_complexity": round(sum(branching) / len(branching), 1),
        "max_complexity": max(branching),
        "pylint": float(re.search(r"rated at (-?[\d.]+)/10", score)[1]),
        "bandit": len(issues),
    }


def main():
    """Порівняти початкову й оновлену системи."""
    result = {
        "before": measure(sorted((ROOT / "legacy").glob("*.py"))),
        "after": measure(sorted((ROOT / "src").rglob("*.py"))),
    }
    text = json.dumps(result, indent=1)
    Path(__file__).with_name("results_metrics.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
