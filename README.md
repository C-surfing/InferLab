# InferLab · 用回答长度预测改进大模型推理调度

用户发送指令后，模型只读取问题和可选上下文，估计回答长度。调度器让预计较短的请求先运行。六层 MiniLM 提供训练目标，三层模型负责常规请求。最高区间概率低于验证集第 20 百分位时，改用六层预测。

## 快速复核

在仓库根目录运行 `python check.py`，无需下载权重。simulation.csv 是 SGLang 模拟汇总，五类负载各三条轨迹，每条 32 个请求。Cascade 相比 FCFS 平均完成时间减少 21.85%，各轨迹 P95 的均值增加 8.67%。Window6 按到达序号每六项分组，组内重排，分别为 −3.60% 和 +1.26%。这些结果采用 Dolly 人工回答长度。

## 训练

在 Linux、Python 3.11 和支持 BF16 的 CUDA 设备上，安装 requirements.txt。自行按原始许可证取得 [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) 的 JSONL，命名为 dolly.jsonl。将 Qwen3-8B 的 tokenizer.json 放入 tokenizer/，将 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) 的 Transformers 权重、配置及 tokenizer 放入 mini/。从根目录依次运行

```bash
python data.py
python teacher.py all
python student.py
```

数据按同指令或相同非空上下文的连通分量划分。预期 10376 / 2211 / 2221。metrics.json 保存验证曲线，student 与 route 的数组顺序为 Spearman、MAE、请求对排序准确率（%）。重新训练会更新文件。

## 自然停止实验

将 Qwen3-0.6B 权重和 tokenizer 放入 qwen/，执行 python generate.py 再执行 python adapt.py。共抽取 2000 个输入，贪心解码，每轮追加最多 256 个词元，遇到 EOS 结束。重复异常与上下文上限单列。这里从头生成，原实验沿用已有 512 词元以内的前缀，批形和数值差异可能改变输出。生成会覆盖 natural.jsonl。

仓库提供训练核心、自然停止实验和模拟结果核算。完整 SGLang 环境、原始数据、个人作业与训练权重未随仓库分发。

自然停止复测中，1991 条正常结束，9 条异常排除。三层模型在 1395 条上适配，验证和测试各 298 条。测试 Spearman 从 0.7088 提升至 0.8243。eos.json 各数组顺序与 metrics.json 相同，val 为逐轮验证相关系数。
