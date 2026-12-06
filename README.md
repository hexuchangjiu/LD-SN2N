# LD-SN2N

**Loop–Drift** · Use LoopSN2N in Fiji to inspect structural changes and response stability on the first denoised image.

[![BioSR microtubules after SN2N denoising, with the Loop Response Map overlaid on the right of the same field](docs/images/biosr-mt.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html)

*BioSR MT · SN2N denoising result D1 (left) and D1 + LRM (right). Both views use the same background adjustment for display. Blue marks structural attenuation, orange marks enhancement. Brighter colors indicate more stable responses.*

[**Interactive demo ↗**](https://hexuchangjiu.github.io/LD-SN2N/lrm.html) · [Read the map](#read-the-map) · [Install](#install) · [Run in Fiji](#run-in-fiji) · [中文指南](docs/zh-CN.md)

## Read the map

**D1** is the image you keep. LoopSN2N starts five independent perturbation streams from D1. Two further cycles in each stream probe how local structures respond. These later images serve only as diagnostics.

[![Simulated filaments, D1 on the left and the same D1 with LRM on the right](docs/images/filaments.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html#simulation)

*Simulated filaments · D1 (left) and D1 + LRM (right).*

**Loop Response Map (LRM)**

![Left to right, structural attenuation to enhancement. Bottom to top, lower to higher response stability.](docs/images/lrm-key.png)

- **Structure** · Blue indicates attenuation relative to D1, orange indicates enhancement. Stronger color indicates a larger change.
- **Stability** · Read from dark to bright within a hue. Brightness increases as the combined effect of the initial shift and variation across streams decreases.

Gray can be the underlying D1 or a neutral or undefined response. A stable response alone cannot establish structural fidelity.

## Install

Close [Fiji](https://fiji.sc/), [download the repository](https://github.com/hexuchangjiu/LD-SN2N/archive/refs/heads/main.zip) and extract it. From the extracted folder, run this command with Python 3.10 or 3.11. Replace the path with the Fiji folder containing `plugins` and `jars`.

```sh
python examples/prepare.py --fiji "C:/Fiji.app"
```

The first installation needs internet access. For BioSR, use Fiji with Java 21. Keep at least 21 GiB free on the drive containing your home folder.

## Run in Fiji

Restart Fiji and open **Plugins → LoopSN2N**. Choose a matching image and model, then click **一键分析** (Analyze).

| Example | Image | Model | Install only this example |
| --- | --- | --- | --- |
| Filaments | `Simulation.tif` | `Simulation.npz` | Add `--example simulation` |
| Microtubules | `BioSR_MT.mrc` | `BioSR_MT.npz` | Add `--example biosr` |

**导出结果** saves `D1.tif` and `LRM.tif` under `LoopSN2N_results` in your home folder. Fiji displays them separately. The figures here overlay the exported LRM on selected structures in D1.

[Example images and display method](docs/examples.md) · [Python core](loop-Drift/loopdrift/) · [License](LICENSE) · [Data credits](NOTICE)

BioSR MT from Chang Qiao and Di Li, [BioSR v9](https://doi.org/10.6084/m9.figshare.13264793.v9), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reconstructed, denoised, cropped and overlaid by LD-SN2N.
