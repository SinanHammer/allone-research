# kb — 科学知识基座原型

试点领域：大模型仅权重的训练后量化（见 `docs/DECISIONS.md` D-006）。

## 目录
| 路径 | 内容 |
|---|---|
| `kb/schema/` | 数据模型：Source、Assertion、Claim、Evidence、Entity、Relation、Hypothesis、Goal |
| `kb/store/` | 只追加的 SQLite 存储、变更提案、风险分级与合并 |
| `kb/pipeline/` | 采集、解析、抽取、核对、归一化、匹配（待实现） |
| `kb/eval/` | 评测框架（待实现） |
| `data/raw/` | 原始解析层（不入 git） |
| `docs/` | `RESEARCH.md` 前期调研，`DECISIONS.md` 设计决策 |
| `tests/` | 测试 |

## 开发
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```
