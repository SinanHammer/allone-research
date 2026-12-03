# allone-research

面向计算类科研任务的 auto research 系统：AI 在已有知识上提出假设，先写下定量预测，再跑真实实验，由确定性的代码判定成败，并把结果（包括失败的）写回，供下一轮使用。

系统的价值在于知识沉淀和方向探索互相喂养：已沉淀的知识指出该研究什么，探索的结果成为新的知识，验证层决定哪些结果可以沉淀。

## 当前状态

| 部分 | 状态 |
|---|---|
| 框架设计 | 已完成，见 [docs/AUTORESEARCH_FRAMEWORK.md](docs/AUTORESEARCH_FRAMEWORK.md) |
| 主干（`autoresearch/`） | 尚未开始实现 |
| 量化知识基座（`kb/`） | 可用。12 篇论文、3,507 条主张；写回闭环只用模拟实验演示过 |
| 真实实验 | 尚未运行过 |

项目最初是一个“科学知识基座”原型，试点领域是大模型仅权重的训练后量化。2026-12-03 起主线调整为通用的 auto research 闭环，原因和过程见 [docs/DECISIONS.md](docs/DECISIONS.md) 的 D-025。原有的知识基座保留，之后作为“读文献”扩展和第一个验收任务的初始知识。

## 设计要点

- **五个模块**：项目层、Agent 层、执行层、验证层、数据体系。
- **闭环是主干**：提假设 → 查重 → 锁定预测 → 写代码并运行 → 收集测量值 → 判定 → 写回。
- **预登记强制**：没有锁定的定量预测和判定标准，实验不能开跑。锁定后任何人都不能修改，只能作废重登。
- **验证层独立于 Agent**：判定和可信度由确定性代码完成。
- **信息隔离**：跑实验的 Agent 看不到预测的数值和判定阈值。
- **人动态介入**：出现连续失败、实测远离预测、预算将尽等情况时推送给人，其余时间自动运行。
- **Agent 运行时自研**：模型以提供方的形式接入，可替换；也可以通过适配器接入外部 Agent 实现。
- **隔离边界是项目文件夹**：Agent 和实验代码的影响范围限于该文件夹。

支持的任务须同时满足：结果由本机运行代码产生、有可量化的指标、单次实验能在预算时间内跑完。

## 实施计划

1. 数据接口、验证层（从 `kb/` 迁入）、项目文件和状态管理。
2. 自研运行时、工具、假模型后端，用假实验跑通完整循环。
3. 推送队列、中断恢复、并行模式、操作命令和报告。
4. 接入真实模型，运行第一个验收任务。

## 目录

| 路径 | 内容 |
|---|---|
| `docs/AUTORESEARCH_FRAMEWORK.md` | 框架设计 |
| `docs/DECISIONS.md` | 全部设计决定的记录（D-001 起） |
| `kb/schema/` | 数据模型：来源、主张、证据、实体、关系、假设、目标 |
| `kb/store/` | 只追加的 SQLite 存储、变更提案、风险分级 |
| `kb/pipeline/` | 论文解析、抽取、核对、归一化、匹配 |
| `kb/verify.py` | 验证等级、来源独立性、传播 |
| `kb/writeback.py` | 假设、预登记、判定、写回、日志重放 |
| `kb/concepts.py`、`kb/views.py` | 概念层、学习路径和领域概览 |
| `data/extract/` | 各论文抽取并核对后的主张 |
| `scripts/` | 构建、查询、评测等命令行脚本 |
| `tests/` | 测试 |

## 使用现有的知识基座

重建基座（数据库文件不入 git，由抽取结果和写回日志重建）：

```powershell
.\.venv\Scripts\python.exe scripts\build_kb.py
```

查询：

```powershell
.\.venv\Scripts\python.exe scripts\query.py "does calibration data matter for GPTQ"
```

```powershell
.\.venv\Scripts\python.exe scripts\query.py --method GPTQ --model Llama-2-7B --task wikitext2
```

演示一次写回闭环（模拟实验，在基座副本上运行，不影响正式基座）：

```powershell
.\.venv\Scripts\python.exe scripts\agent_cycle.py --demo
```

生成学习路径和领域概览：

```powershell
.\.venv\Scripts\python.exe scripts\view.py path quarot
```

```powershell
.\.venv\Scripts\python.exe scripts\view.py overview "calibration data"
```

## 开发

需要 Python 3.11 或更高版本。

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## 已知的局限

- 历史回测的结果是负面的：使用基座的一组命中率 27%，不使用的一组 47%（各 15 条，差别不显著）。主要原因是模型的训练数据里已经包含这些论文。详见 [docs/BACKTEST_REPORT.md](docs/BACKTEST_REPORT.md)。
- 绝大多数主张只有单一来源，验证等级的区分能力还没有得到证明。
- 写回闭环目前只有模拟实验，还没有 AI 自己产出的新知识。
