# tools

English | [中文](README.zh-CN.md)

| file | what |
|---|---|
| `relimport.py` | Vendoring a new operator tree: rewrites the tree's absolute imports of its own modules into package-relative ones, so several trees that share top-level module names can live in one process. Only import lines change, which is the one edit the read-only rule allows. `python3 tools/relimport.py <tree root>` rewrites; `--check` reports what is left and exits 1 if anything is. |

Shared plugin pattern: [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).
