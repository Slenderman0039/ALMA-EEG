"""Chiusura degli import del modulo ALMA-EEG (analisi AST, nessuna esecuzione): file .py di eeg/ che servono all'app
e librerie esterne usate. Nessun dato, nessuno script di training.
Uso: python module_files.py EEG_DIR  -> file locali (uno per riga), poi '# terze parti: ...'"""
import ast
import sys
from pathlib import Path

STDLIB = set(sys.stdlib_module_names)


def _imports(f: Path) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.add(n.module.split(".")[0])
    return out


def closure(eeg: Path) -> tuple[list[str], list[str]]:
    eeg = eeg.resolve()
    todo = sorted((eeg / "app/eegassist").glob("*.py"))
    seen, third = set(), set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for name in _imports(f):
            local = eeg / f"{name}.py"
            if local.exists():
                todo.append(local)
            elif name not in STDLIB and name != "eegassist":
                third.add(name)
    return sorted(p.relative_to(eeg).as_posix() for p in seen), sorted(third)


if __name__ == "__main__":
    files, third = closure(Path(sys.argv[1]))
    print("\n".join(files))
    print("# terze parti:", " ".join(third))
