# tools

[English](README.md) | 中文

| 文件 | 作用 |
|---|---|
| `relimport.py` | vendor 新的算子目录时用：把目录里对自身模块的绝对 import 改写成包内相对 import，这样多个共用顶层模块名的算子目录可以在同一个进程里共存。只改 import 行，这是"算子目录只读"规则允许的唯一改动。`python3 tools/relimport.py <目录根>` 执行改写；`--check` 报告剩下没改的，只要有就返回 1。 |

通用插件模式见 [docs/ARCHITECTURE.zh-CN.md](../docs/ARCHITECTURE.zh-CN.md)。
