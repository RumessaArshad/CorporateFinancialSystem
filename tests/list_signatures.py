import ast
from pathlib import Path

for path in sorted(Path("students/student_1").glob("*.py")):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = [a.arg for a in node.args.args]
            print(f"{path.name}: {node.name}({', '.join(args)})")
