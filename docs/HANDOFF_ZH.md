# 同学接续说明：C4 等变模型

> 以下是分工时的原始说明。当前版本的 C4 实现和验证见 [C4.md](C4.md)。公共训练器新增了依赖版本检查，源码哈希已变更。请按 [README](../README.md) 在同一设备重跑三个模型，保留原始 A/B 归档供核对。

本仓库按两条工作线分工。Fan 负责数据划分、A/B 两种基线、共同训练与准确率评估；你负责 C4 等变模型 C、特征/输出对称性验证、三种方法的计算成本对比。核心问题是 **C 是否比 B 更有效**；仅比较 A 与 B 不能说明结构等变性的收益。

## 先看哪些文件

1. `README.md`：安装、运行和当前完成状态。
2. `docs/PROTOCOL.md`、`configs/protocol.json`：已经固定的实验规则。
3. `rotation_project/models.py`：基线和模型工厂；`rotation_project/train.py`：共同训练流程。
4. `rotation_project/metrics.py`：统一四旋转评估定义。
5. `splits/splits.json`：实际样本索引。请直接复用，不重新随机划分。
6. `results/baselines/`：实际运行的 A/B 记录、统计和图；不要把它们当作可用于调参的验证集。

## 你的第一个提交

新建自己的分支，如 `classmate/c4-model`。在 `rotation_project/equivariant.py` 实现：

```python
def build_model(config):
    # Return a torch.nn.Module; construct escnn field types internally.
    ...
```

模型接收普通 float32 张量 `[batch, 1, 28, 28]`，已经归一化到 [-1, 1]；返回普通张量 `[batch, 10]` logits。模型类还须暴露 `convolutional_depth = 3`。`escnn.GeometricTensor` 的封装与解封装留在模型内部。不要在输出前做 softmax，共同训练器使用交叉熵。

特征层使用 C4 群的合适表示；经过方向与空间池化后输出旋转不变分类分数。使用三层特征块，并把可训练参数量控制在基线的 90%–110%。先打印参数数目、记录每层表示与通道配置，再跑正式实验。项目提供的参数量检查不是等变性证明。

可以把 C 的层拆成多个文件，但所有本地辅助代码都应放在 `rotation_project/` 内。C 的源码身份包含这个包内的全部 Python 文件；改动辅助层也会拒绝混用旧结果。添加或修改这些额外文件不会改变 A/B 的源码身份。不要修改公共训练器后直接拼接旧基线。

`escnn` 是你的新增依赖；基线不需要它。本次没有验证 escnn 安装或 C 模型。请固定你实际验证过的版本并记录环境，避免为安装 C 而悄悄升级已有基线依赖。需要更换环境时，三种方法的最终计时必须在同一环境与硬件下重新测量。

正式 sweep 开始前提交并冻结源码和 Python 环境；进程运行期间不要修改模型或辅助文件，也不要安装/升级依赖。Python 会缓存已导入模块，当前源码哈希不能保证检测到运行期间所有改动。需要修改时先停止进程，保留旧记录，在新的 `--runs-dir` 中按同一版本重跑 C 的完整 9 次实验。

当前自动环境检查覆盖 A/B 的 PyTorch、NumPy、Python、设备和确定性设置，**尚未包含 escnn 及其新增依赖**。你的 C 接入工作须记录这些版本，并补充恢复、模型复测和汇总时的版本一致性检查。在这一步完成前，不能把自动检查通过理解为 C 的依赖环境也完全一致；更换 C 依赖后不要恢复旧运行或混合旧种子结果。

## 先证明接入正确

- 对输入的 0/90/180/270 度旋转，数值检查每个特征块满足 `f(gx)` 与 `rho(g)f(x)` 一致；群作用应同时包含空间和方向通道变换，不能只旋转特征图片。
- 单独检查输出 logits 的不变性，报告最大绝对误差、相对误差、容差、输入数量和 dtype。仅 argmax 类别相同不够。
- 使用多张非对称的随机/验证图像，覆盖中间层和下采样。检查 stride、pooling、边界处理和坐标约定。
- 用 `eval()` 模式做确定性检查；再用一次训练反向传播确认梯度可用。
- 不要把 45 度误差当作违反 C4 等变性；45 度属于可选的群外泛化实验。

## 接着运行你的 9 次实验

先跑一个独立输出目录的短试验，检查模型接口、保存/读取、验证与测试流程；试验结果不能混入正式表格。正式训练使用同一配置：

```bash
python -m rotation_project sweep --methods c4 --config configs/protocol.json --data-dir data --splits-dir splits --runs-dir runs --device cuda --resume
```

这对应 3 个训练规模 × 3 个随机种子，各训练 30 epochs。C 不使用旋转数据增强，不更改 A/B 的验证规则、数据划分和训练预算。遇到实现问题时保留失败日志；不要用失败前的部分结果冒充完整的三次重复。

只新增 C 时，可先在 PowerShell 导入已有基线。以下命令会拒绝覆盖你已有的 A/B 运行目录：

```powershell
if ((Test-Path runs/cnn) -or (Test-Path runs/cnn_aug)) { throw '已有基线运行目录，请先检查，不要覆盖。' }
New-Item -ItemType Directory -Path runs -Force | Out-Null
Copy-Item -Path results/baselines/runs/cnn,results/baselines/runs/cnn_aug -Destination runs -Recurse -ErrorAction Stop
# 核对导入文件与已发布的原始清单一致；任何错误都应停止，不继续汇总。
$baselineHashes = Get-Content results/baselines/SHA256SUMS.json -Raw | ConvertFrom-Json
foreach ($entry in $baselineHashes.PSObject.Properties) {
    if ($entry.Name.StartsWith('runs/')) {
        $actualHash = (Get-FileHash -LiteralPath $entry.Name -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        if ($actualHash -ne $entry.Value) { throw "基线文件校验失败：$($entry.Name)" }
    }
}
```

如果复制或校验报错，保留失败目录排查或换一个干净的工作副本；不要忽略错误继续运行。汇总器会为输出文件生成新校验值，但不会替你证明一个损坏的输入 checkpoint 本身有效。

完成 C 后运行 `python scripts/summarize.py --runs-dir runs --methods cnn cnn_aug c4 --output-dir results/combined --archive`。输出目录必须不存在；第二次汇总请换新目录名。计时与环境保留在逐次记录中，脚本不会把跨硬件计时自动汇总为性能结论。

中断恢复从完整保存的 `last.pt` 开始。如果第一次保存尚未完成，只留下部分文件，程序会拒绝恢复；保留该目录并选择新的 `--runs-dir` 重跑。这个限制不会把部分训练误记为完成。

## 最后交付什么

1. C 模型源码、依赖版本、各层说明、参数计数，以及独立的数值等变/不变性测试。
2. 9 次正式运行的配置、每 epoch 日志、选中模型、测试指标和环境信息。
3. 同硬件条件下 A/B/C 的计算成本分析：训练时间定义，推理 batch size、warm-up、重复次数、CUDA 同步和统计方式。
4. 合并后的准确率–数据量图、准确率–成本图，以及按 seed 配对的 C–B 差异。完整保留 A/B 原始结果，不覆盖。
5. 报告中的等变方法、验证和成本分析；一起讨论负结果、局限性和结论。完整报告正文仍共用 4 页，不是每人 4 页。

提交 PR 前运行离线测试，检查 `git diff`，确认没有上传原始数据、私密文件或无关环境目录。展示内容按各自方法/结果分工，并遵守课程全员参与要求。

## 不应更改的比较条件

固定 split、seed、epoch、optimizer、batch size、checkpoint 规则和指标定义。若发现必须修改的设计错误，先记录原因和新协议版本，重新运行受影响的全部方法；不把不同协议的结果拼成一张公平比较表。
