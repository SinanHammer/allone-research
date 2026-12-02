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

## 使用
```powershell
.\.venv\Scripts\python.exe scripts\build_kb.py
```
```powershell
.\.venv\Scripts\python.exe scripts\query.py "does calibration data matter for GPTQ"
```
```powershell
.\.venv\Scripts\python.exe scripts\query.py --method GPTQ --model Llama-2-7B --task wikitext2
```
```powershell
.\.venv\Scripts\python.exe scripts\agent_cycle.py --demo
```
```powershell
.\.venv\Scripts\python.exe scripts\view.py path quarot
```
```powershell
.\.venv\Scripts\python.exe scripts\view.py overview "calibration data"
```
`build_kb.py` 从流水线输出重建 `data/kb/kb.sqlite`（含匹配、验证等级，并重放写回日志）；`query.py` 返回相关主张及其证据、验证等级、矛盾和实验检验；`agent_cycle.py --demo` 在基座副本上演示一次完整的写回闭环（模拟实验，不影响正式基座）。

## 开发
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```
