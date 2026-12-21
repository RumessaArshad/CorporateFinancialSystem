import ast
from pathlib import Path

for path in sorted(Path("students/student_1").glob("*.py")):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    print(f"{path.name}: {', '.join(names) or '(koi function nahi)'}")
