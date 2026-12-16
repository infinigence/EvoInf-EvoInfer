"""Rewrite a vendored operator tree's absolute imports of its own modules into package-relative ones, so that several
trees that put their own directories on sys.path and share top-level module names (op_moe, seams, k3m_*, ...) can live
in one process. Only import statements change (the operator-tree rule); every other line is left byte for byte.

usage: python3 tools/relimport.py <tree root> [--check]

A module name X imported from a file in directory D resolves, as the tree's own sys.path inserts made it, to D/X
(a sibling: the directory of the importing kernel is on sys.path) or to <root>/X; the rewrite names that place
relatively. --check: report remaining absolute imports of tree modules and exit 1 if any."""
import ast
import sys
from pathlib import Path


def local_names(d: Path):
    return {p.stem for p in d.glob('*.py') if p.stem != '__init__'} | {p.name for p in d.iterdir()
                                                                       if p.is_dir() and (p / '__init__.py').exists()}


def target(root: Path, d: Path, name: str):
    """The relative prefix ('.', '..', ...) under which ``name`` (first component) is found from directory ``d``."""
    up, cur = 1, d
    while True:
        if name in local_names(cur):
            return '.' * up
        if cur == root:
            return None
        cur, up = cur.parent, up + 1


def rewrite(root: Path, path: Path, check: bool):
    src = path.read_text()
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    edits, left = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            pre = target(root, path.parent, node.module.split('.')[0])
            if pre:
                edits.append((node, f'from {pre}{node.module} import'))
        elif isinstance(node, ast.Import):
            hits = [(a, target(root, path.parent, a.name.split('.')[0])) for a in node.names]
            if any(p for _, p in hits):
                if len(node.names) != 1 or '.' in node.names[0].name:
                    left.append((node.lineno, ast.get_source_segment(src, node)))
                    continue
                a, pre = hits[0]
                edits.append((node, f'from {pre} import {a.name}' + (f' as {a.asname}' if a.asname else '')))
    if check:
        return [(n.lineno, ast.get_source_segment(src, n)) for n, _ in edits] + left
    assert not left, f'{path}: imports this tool does not rewrite: {left}'
    for node, new in edits:
        i = node.lineno - 1
        line = lines[i]
        seg = ast.get_source_segment(src, node)
        if isinstance(node, ast.ImportFrom):
            head = line[node.col_offset:].split(' import', 1)[0] + ' import'
            assert head.replace(' ', '') == f'from{node.module}import', (path, line)
            lines[i] = line[:node.col_offset] + new + line[node.col_offset + len(head):]
        else:
            assert '\n' not in seg and line[node.col_offset:].startswith(seg), (path, line)
            lines[i] = line[:node.col_offset] + new + line[node.col_offset + len(seg):]
    path.write_text(''.join(lines))
    return len(edits)


def main():
    root = Path(sys.argv[1]).resolve()
    check = '--check' in sys.argv
    total, bad = 0, []
    for path in sorted(root.rglob('*.py')):
        r = rewrite(root, path, check)
        if check:
            bad += [(str(path.relative_to(root)), *x) for x in r]
        else:
            total += r
    if check:
        for b in bad:
            print('absolute import left:', *b)
        sys.exit(1 if bad else 0)
    print(f'{root}: {total} import statements rewritten')


if __name__ == '__main__':
    main()
