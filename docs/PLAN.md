# 目标
Transformer 诊断可视化 + 论文级导出 + LLM 证据解释

# 第一版范围（只做这些）
- 模型：gpt2 / tiny-gpt2
- 探针：参数预算、注意力熵、头消融排序、CKA
- 输出：结构化 JSON
- 导出：一张多面板 SVG + LaTeX figure
- 前端：只做静态预览，不做交互
- LLM：最后接，只解释，不碰数值

# 明确不做
- CNN、LLM 全支持、自动修复、训练监控、TikZ 生成