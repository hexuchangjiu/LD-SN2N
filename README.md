# LD-SN2N

**LoopSN2N** probes how a denoiser responds along individual structures. In Fiji, compare the first reconstruction (D1) with a Loop Response Map (LRM). The [Python modules](#python-core) also provide the training losses for **DriftingSN2N**.

[**Explore the images**](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=en#biosr) · [Read the map](#read-the-map) · [Install](#install) · [Run in Fiji](#run-in-fiji) · [Python core](#python-core) · [中文指南](docs/zh-CN.md)

[![BioSR microtubules. The same filaments continue across the divider from grayscale D1 into the response overlay.](docs/images/biosr-mt.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=en#biosr)

*BioSR microtubules.* Follow a filament across the divider. The left shows D1 in grayscale. The right adds the response map at the same coordinates. Both views suppress diffuse background for display. [Image preparation](docs/examples.md#display-method)

## Read the map

Use **D1** for image measurements. Starting from this image, LoopSN2N runs five independent perturbation streams. In each stream, two more rounds of perturbation and denoising produce D2 and D3. Their responses describe how the denoiser treats each part of the image.

[![Simulated filaments in D1, with local response colors overlaid to the right of the divider.](docs/images/filaments.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=en#simulation)

*Simulated filaments.* [Move the divider](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=en#simulation) across a crossing to compare neighboring branches.

![Loop Response Map key. Blue to orange indicates decreasing to increasing gradient magnitude. Stability increases from bottom to top.](docs/images/lrm-key.png)

- **Color** shows the change in local gradient magnitude relative to D1. Blue means attenuation, orange means enhancement. Stronger color indicates a larger change.
- **Lightness** shows stability. Within a hue, brighter regions have a more stable response to perturbations.

A bright blue filament can lose contrast consistently. A slight shift can also change the local gradient. Check the same site in D1 and the input before interpreting a gap. Gray in the overlay can be the D1 background, a near-neutral response or a region with too little gradient to interpret.

## Install

The public Fiji plugin runs **two supplied image–model pairs**. It verifies both files by checksum. **浏览文件…** (Browse) locates a copy of a supplied file. Custom images, other weights and batch screening are outside this release.

Close [Fiji](https://fiji.sc/), [download and extract LD-SN2N](https://github.com/hexuchangjiu/LD-SN2N/archive/refs/heads/main.zip), then open a terminal in the extracted folder. Use Python **3.10 or 3.11** with internet access for the first installation. Replace the path below with the Fiji folder containing `plugins` and `jars`.

```sh
python examples/prepare.py --fiji "C:/Fiji.app"
```

This installs both examples. BioSR requires **Java 21** in Fiji. Analysis needs **21 GiB free on the drive containing your home folder**, even if Fiji is installed elsewhere. To check the default results location and free space without installing anything, run `python examples/prepare.py --check-space`.

| Example | Image | Model | To install just this pair, append |
| --- | --- | --- | --- |
| Simulated filaments | `Simulation.tif` | `Simulation.npz` | `--example simulation` |
| BioSR microtubules | `BioSR_MT.mrc` | `BioSR_MT.npz` | `--example biosr` |

## Run in Fiji

1. Restart Fiji and open **Plugins → LoopSN2N**. Select a pair from the table and click **一键分析** (Analyze).
2. Inspect D1 on the left and the full LRM on the right. Scroll to zoom both views, drag to pan and double-click to fit the field. **对照输入** (Compare with input) switches the left view while the map stays in place.
3. Use **查看循环** (View first stream) to follow the same site through six frames. In BioSR, the input is the SIM reconstruction presented to the network.
4. Click **导出结果** (Export results). Keep the complete folder under `LoopSN2N_results/Exports` in your home directory. **重开导出** reopens the last export. Hold **Shift** while clicking it to choose another export.

Use `D1.tif` and the numerical maps for measurements. The web viewer overlays selected pixels for inspection. A **PASS** describes the response under the example settings only. [Fiji window, exports and checks](docs/examples.md#fiji-window)

## Python core

[LoopSN2N](loop-Drift/loopdrift/loop.py) generates feedback trajectories and computes response statistics. [Local maps](loop-Drift/loopdrift/loop_map.py) report stability and gradient gain. [DriftingSN2N](loop-Drift/loopdrift/drifting.py) computes the feature drift used by the [training objectives](loop-Drift/loopdrift/objectives.py).

Both Fiji examples use frozen SN2N models. The [numerical checks](.github/workflows/python.yml) show how to generate a trajectory, render a map and compute gradients for the student model.

---

[Image notes](docs/examples.md) · [Software license](LICENSE) · [Data and model credits](NOTICE)

BioSR microtubules from Chang Qiao and Di Li, [BioSR v9](https://doi.org/10.6084/m9.figshare.13264793.v9), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). LD-SN2N reconstructed, denoised and cropped the images and added the response overlay.
