# nnviz

**在线 Demo：** <https://nyxfelinelabs.github.io/nn-viz/> — 可直接上传本地 `config.json` 查看模型结构、参数预算、拓扑和 Architecture Lint，文件只在浏览器中解析。

面向 Transformer 的数值诊断工具：把参数预算、注意力熵、头消融和层间 CKA 变成可复现的 JSON、论文级图表与证据约束分析报告。

![GPT-2 small 四面板诊断图](examples/gpt2-small/fig.png)

## 交互式报告预览

HTML 报告包含四个可 hover 的 Plotly 面板，并在底部展示 evidence-constrained analysis。

![GPT-2 small HTML 报告截图](examples/gpt2-small/report.png)

## 安装

需要 Python 3.12 或更高版本。

```bash
uv pip install -e .
```

也可以使用：

```bash
python -m pip install -e .
```

安装后可使用模块入口，也可使用 `nnviz-probe`、`nnviz-render`、`nnviz-report` 和 `nnviz-analyze` 四个命令。

## 快速开始

下面三行在 Bash 中依次完成探针、静态图、分析，并生成包含 rule-based 分析的 HTML 报告。为保证报告已包含分析结果，`report` 放在 `analyze` 之后：

```bash
python -m nnviz.probe --model gpt2-small --text "The quick brown fox jumps over the lazy dog." --out out.json && \
python -m nnviz.render --in out.json --out fig --format svg,pdf,tex && \
python -m nnviz.analyze --in out.json --out out.json && python -m nnviz.report --in out.json --out report.html
```

生成文件为 `out.json`、`fig.svg`、`fig.pdf`、`fig.tex` 和 `report.html`。

## LLM 证据约束分析

分析层先从 JSON 构造紧凑的 evidence summary，再让 LLM 组织叙事；LLM 不计算或提供报告中的数值，finding 与 hypothesis 只能通过 evidence path 引用原始 JSON。

| 环境变量 | 作用 |
| --- | --- |
| `NN_VIZ_LLM_API_KEY` | API key；未设置时不发起 LLM 请求 |
| `NN_VIZ_LLM_PROVIDER` | `openai`、`anthropic` 或 `openai-compatible` |
| `NN_VIZ_LLM_BASE_URL` | 可选，自定义 API base URL |

没有 API key、调用失败、响应不是合法 JSON 或 evidence 校验失败时，命令不会报错，而是自动使用确定性的 `rule-based` 分析。所有引用都会重新解析原始探针 JSON；不存在或数值不一致的条目会被丢弃并记录到 `validation_issues`。

## 四个面板

- **A 参数预算**：按参数数量展示前 15 个组件，并把剩余部分合并为 `other`，用于定位容量主要花在哪里。
- **B 注意力熵**：展示最后一个 query 位置在不同 layer/head 上的自然对数熵，用于比较注意力集中程度。
- **C 头消融**：逐一将单个 head 的 attention pattern 清零，以最后 query 的 `KL(original || ablated)` 衡量该 head 的输出影响。
- **D CKA**：用线性 CKA 比较各层 post-block 残差流，用于观察层间相似度与表示变化。

## 可复现示例

`examples/gpt2-small/` 包含完整的 `out.json`、四面板 `fig.svg`、`fig.pdf`、`fig.tex`、`fig.png`、`report.html` 和报告截图 `report.png`。示例分析强制使用 `rule-based`，不依赖 API key。

在仓库根目录运行：

```bash
PYTHON=.venv/bin/python bash examples/gpt2-small/run.sh
```

Windows Git Bash 可使用：

```powershell
$env:PYTHON = '.venv/Scripts/python.exe'
bash examples/gpt2-small/run.sh
```

脚本固定文本为 `The quick brown fox jumps over the lazy dog.`，并需要 `pdftoppm` 把 PDF 转成 `fig.png`。

## 范围与限制

目前只支持 **GPT-2 small**，只做 Transformer 数值诊断，不提供自动修复或自动生成模型 patch。分析结论用于提出可验证假设，不能替代针对目标任务设计的对照实验。

当前不包含：多模型或任意架构支持、GPU 工作流、训练监控、交互式前端框架、头/层联动筛选、3D、动画、自动改模型、PyPI 发布配置或 GitHub 仓库设置。
