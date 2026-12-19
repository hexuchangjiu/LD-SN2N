# LD-SN2N 中文指南

**LoopSN2N** 用可控扰动检查去噪器对局部结构的响应。在 Fiji 中，可以并排查看首次重建图像 D1 和循环响应图（LRM）。[Python 核心代码](#python-核心代码)还提供了 **DriftingSN2N** 的训练损失。

[**交互看图**](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=zh#biosr) · [读懂循环响应图](#读懂循环响应图) · [安装](#安装) · [运行](#运行) · [Python 核心代码](#python-核心代码) · [English](../README.md)

[![BioSR 微管沿同一视野跨过分界线，左侧为 D1，右侧在相同位置叠加循环响应图。](images/biosr-mt.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=zh#biosr)

*BioSR 微管。* 沿一根微管跨过分界线，左侧是灰度 D1，右侧在相同位置叠加局部响应。为便于观察，两侧显示时都压低了弥散背景。[图像显示方法](examples.md#display-method)

## 读懂循环响应图

**保留 D1 用于后续分析。** 从同一幅 D1 出发，LoopSN2N 在五条独立扰动流中分别进行两轮扰动与去噪，得到 D2 和 D3。通过这些图像，可以观察去噪器再次处理同一段结构时发生了什么变化。

[![仿真细丝的首次去噪结果 D1，分界线右侧叠加局部响应。](images/filaments.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=zh#simulation)

*仿真细丝。* 在细丝交叉处[拖动分界线](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=zh#simulation)，对照相邻分支的响应。

![循环响应图色标，左蓝右橙分别表示梯度减弱和增强，稳定性自下而上增加。](images/lrm-key.png)

- **看颜色。** 相对于 D1，蓝色表示局部梯度幅值减小，橙色表示增大。颜色越饱和，变化幅度越大。
- **看明暗。** 在相同色相下，越亮表示响应越稳定。

亮蓝色表示一段细丝的局部对比度在扰动后稳定地减弱。轻微的位置偏移也会改变局部梯度。判断细丝是否断裂时，请回到 D1 和输入图像核对同一位置。叠加图中的灰色可能来自灰度底图、接近零的变化或梯度不足的区域。

## 安装

公开版 Fiji 插件支持**下表中的两组配套图像与模型**，会校验两份文件的内容。“浏览文件…”用于定位另存的配套文件。当前版本不支持替换为同尺寸自有图像、导入其他权重或批量筛选模型。

关闭 [Fiji](https://fiji.sc/)，[下载并解压仓库](https://github.com/hexuchangjiu/LD-SN2N/archive/refs/heads/main.zip)，在解压后的根目录打开终端。首次安装需联网，使用 Python **3.10 或 3.11**。将命令中的路径替换为包含 `plugins` 和 `jars` 的 Fiji 目录。

```sh
python examples/prepare.py --fiji "C:/Fiji.app"
```

默认安装两个示例。BioSR 示例需要 Fiji 使用 **Java 21**。运行前，请在**用户主目录所在磁盘预留至少 21 GiB**。即使 Fiji 装在其他磁盘，结果默认也会保存在用户主目录。运行 `python examples/prepare.py --check-space` 可单独查看默认结果目录和剩余空间，无需安装。

| 示例 | 图像 | 模型 | 仅安装该示例时在命令末尾追加 |
| --- | --- | --- | --- |
| 仿真细丝 | `Simulation.tif` | `Simulation.npz` | `--example simulation` |
| BioSR 微管 | `BioSR_MT.mrc` | `BioSR_MT.npz` | `--example biosr` |

## 运行

1. 重启 Fiji，打开 **Plugins → LoopSN2N**，按上表选择图像和模型，点击**一键分析**。
2. 左侧显示 D1，右侧显示完整 LRM。滚轮同步缩放，拖动平移，双击恢复全幅。勾选**对照输入**可切换左侧图像，右侧响应图保持不动。
3. 点击**查看循环**，沿第一条扰动流查看六帧图像，依次为输入、D1、再扰动输入、D2、再扰动输入、D3。BioSR 的输入是经 SIM 重建后送入网络的图像。
4. 点击**导出结果**。保留用户主目录下 `LoopSN2N_results/Exports` 中的完整导出文件夹。点击**重开导出**可查看上次的结果，按住 **Shift** 再点击可选择其他导出目录。

定量测量请使用 `D1.tif` 与导出的数值图。网页仅在选定结构上叠色。界面显示“本例响应通过”只代表该示例满足插件的响应检查条件，不能据此判定模型适用于其他样本。[插件窗口与导出文件说明](examples.md#fiji-window)

## Python 核心代码

[LoopSN2N](../loop-Drift/loopdrift/loop.py) 生成反馈轨迹并计算响应统计量。[局部响应图模块](../loop-Drift/loopdrift/loop_map.py)计算稳定性与梯度增益。[DriftingSN2N](../loop-Drift/loopdrift/drifting.py) 计算特征漂移，供[训练目标模块](../loop-Drift/loopdrift/objectives.py)调用。

Fiji 的两个示例使用冻结的 SN2N 模型。[数值测试](../.github/workflows/python.yml)给出了反馈探测、响应图渲染和学生网络梯度计算的简短示例。

---

[图像说明](examples.md) · [软件许可](../LICENSE) · [数据与权重来源](../NOTICE)

微管数据来自 Chang Qiao 和 Di Li 发布的 [BioSR v9](https://doi.org/10.6084/m9.figshare.13264793.v9)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。LD-SN2N 完成重建、去噪、裁剪与响应图叠加。
