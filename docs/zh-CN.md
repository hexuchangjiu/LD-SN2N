# LoopSN2N 中文指南

[**在线交互演示 ↗**](https://hexuchangjiu.github.io/LD-SN2N/lrm.html) · [English](../README.md)

[![BioSR 微管同一视野，左侧为首次去噪图 D1，右侧在 D1 上叠加 LRM](images/biosr-mt.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html)

*BioSR 微管 · 左侧为 SN2N 去噪结果 D1，右侧叠加 LRM。两侧仅在显示时抑制微弱背景。蓝色表示结构减弱，橙色表示结构增强。颜色越亮，响应越稳定。*

## 读懂循环响应图

BioSR 示例采用经 500 步配对曝光微调的 SN2N 模型。**首次去噪结果 D1 是最终保留的图像。** 从 D1 出发，LoopSN2N 在五条独立扰动流中各进行两轮循环。后续图像 D2 和 D3 只用于观察局部结构如何响应扰动。

[![仿真丝状结构，左侧为 D1，右侧在同一幅 D1 上叠加 LRM](images/filaments.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html#simulation)

*仿真丝状结构 · 左侧为 D1，右侧为 D1 + LRM。*

![横向从蓝到橙表示结构由减弱到增强，纵向从暗到亮表示响应稳定性由低到高](images/lrm-key.png)

- **结构变化**沿横向读。相对 D1，蓝色表示局部结构减弱，橙色表示增强。颜色越饱和，变化幅度越大。
- **响应稳定性**沿纵向读。同一色相下，越亮表示响应越稳定，越暗表示稳定性越低。稳定性综合考虑首轮变化和不同扰动流之间的波动。

明暗只在 LRM 着色区域内解读。灰色可能来自 D1 底图、接近零的变化或无法判读的区域。响应稳定也不能证明结构恢复准确。例如，亮蓝色表示结构减弱且响应较稳定。

## 安装

关闭 [Fiji](https://fiji.sc/)，[下载并解压仓库](https://github.com/hexuchangjiu/LD-SN2N/archive/refs/heads/main.zip)。使用 Python 3.10 或 3.11，在仓库根目录运行下方命令。请将示例路径替换为含有 `plugins` 和 `jars` 的 Fiji 目录。

```sh
python examples/prepare.py --fiji "C:/Fiji.app"
```

首次安装需要联网。BioSR 示例需要 Fiji 使用 Java 21。用户主目录所在磁盘至少预留 21 GiB。若只安装一种示例，可在命令末尾加 `--example simulation` 或 `--example biosr`。

## 运行

重启 Fiji，打开 **Plugins → LoopSN2N**。选择下表中的一对图像和模型，点击 **一键分析**。

| 示例 | 图像 | 模型 |
| --- | --- | --- |
| 仿真丝状结构 | `Simulation.tif` | `Simulation.npz` |
| BioSR 微管 | `BioSR_MT.mrc` | `BioSR_MT.npz` |

插件窗口分别显示 D1 和完整 LRM。网页示例将 LRM 叠加在 D1 的结构上。点击**对照输入**查看输入，点击**查看循环**检查第一条扰动流。

点击**导出结果**将 `D1.tif`、`LRM.tif` 等保存至用户主目录下的 `LoopSN2N_results`。点击**重开导出**可再次查看。

[示例与叠加方法](examples.md) · [BioSR v9，Chang Qiao 与 Di Li](https://doi.org/10.6084/m9.figshare.13264793.v9) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
