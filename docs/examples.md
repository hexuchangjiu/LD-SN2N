# Image notes

[LD-SN2N](../README.md) · [Interactive comparison](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=en) · [Fiji window](#fiji-window) · [Exported files](#exported-files) · [中文指南](zh-CN.md)

The two examples start from different measurements. Both use a frozen denoiser and five streams of three states each. Sharing D1 across streams gives **11 full-image denoising calls** per example.

## BioSR microtubules

[![Microtubules in BioSR Cell_002. The right side adds response colors to the same field.](images/biosr-mt.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=en#biosr)

Nine measured SIM frames from `Cell_002`, level 05, are stored in `BioSR_MT.mrc` (9 × 502 × 502, unsigned 16-bit). The left input view in Fiji shows the reconstructed image supplied to SN2N. The model in `BioSR_MT.npz` was fine-tuned for 500 steps on paired exposures. D1 and the response map each span 1004 × 1004 pixels.

At each feedback step, the example simulates another set of nine detector frames, reconstructs them with fairSIM and applies the same denoiser. The simulated exposures use a model specific to this example.

## Simulated filaments

[![Simulated filament crossings in grayscale and with the response map overlaid.](images/filaments.png)](https://hexuchangjiu.github.io/LD-SN2N/lrm.html?lang=en#simulation)

`Simulation.tif` contains one 2048 × 2048, 8-bit plane. The example uses `Simulation.npz` and adds a fresh Gaussian noise field before each subsequent denoising step. All states retain the original pixel grid.

## How to read the colors

![Gradient attenuation on the left and enhancement on the right. Stability increases from bottom to top.](images/lrm-key.png)

**Across the key** the color tracks local gradient magnitude relative to D1. At each state, the algorithm first averages images across streams and then smooths the gradient magnitude. At each pixel it takes the gain furthest from 1, choosing the earliest state in a tie. The color scale uses the natural logarithm of this gain, clipped to ±0.4 for display.

**Up the key** stability increases from 0 to 1. Lightness reflects the initial departure from D1 and the largest variance across streams. A blue segment may be bright if its contrast decreases consistently. A shift in position can also change the gradient at a fixed pixel.

## Display method

The static comparisons in the README and this guide use D1 and LRM display buffers from [a9e71b1](https://github.com/hexuchangjiu/LD-SN2N/tree/a9e71b1). The left 47% of each static figure shows grayscale D1. The right side uses the identical coordinates and switches to exported LRM colors within a display mask. The mask intersects the project’s multiscale support estimate with D1 display values of at least 42 on the 0–255 scale. This additional cutoff is specific to these illustrations. It can leave dim structures uncolored.

Both BioSR views use the same display adjustment. It suppresses diffuse background while retaining more intensity along narrow, continuous ridges. Very faint or isolated features can disappear. Use the exported D1 for intensity or continuity measurements. The simulation display is unchanged.

<details>
<summary>BioSR display transform and crop coordinates</summary>

For an 8-bit value v, the background subtraction is 30 levels up to v = 30, tapering smoothly to 12 levels at v = 86 and above. The transition uses smoothstep, S(t) = t²(3 − 2t) with t clipped to [0, 1]. The subtraction is 30 − 18 S((v − 30) / 56).

For pixels with v ≥ 8, the renderer tests 16 line orientations. At distances 2 through 8 pixels on each side, it compares the line to the brighter of two flanks 5 pixels away. It averages the clipped contrasts (difference minus 3, divided by 20, limited to [0, 1]) on each half and takes the smaller mean. The best orientation gives a score q. The renderer smooths S((q − 0.20) / 0.49) with a Gaussian (σ = 1.55 px), multiplies by 2.1 and clips to [0, 1] to obtain w. The displayed gray value is the larger of the background-subtracted intensity and w × max(v − 12, v / 2), rounded to the nearest integer. The adjustment does not add or interpolate filament pixels.

Before resizing, each selected pixel retains its original LRM RGB value. All other pixels use the grayscale display described above. The display mask does not modify the source TIFFs or scores. Use the full exported map and numerical arrays for measurements.

The BioSR crop begins at (32, 403) and spans approximately 940 × 388 source pixels. The simulation crop begins at (199, 540) and spans approximately 1650 × 681 pixels.

</details>

## Fiji window

![LoopSN2N in Fiji. The left pane shows the first reconstruction and the right pane shows the full response map.](images/fiji.png)

The window above was rendered offscreen with the released plugin and a completed simulation. Fiji displays the complete LRM alongside D1. The web illustrations show colors on selected structures only.

| Control | What to look for |
| --- | --- |
| **浏览文件…** · Browse | Locate the supplied image or model if you moved it. The plugin checks the contents of both files. |
| **对照输入** · Compare with input | The left pane switches between the network input and D1. The right pane stays on the same LRM. |
| **全幅** · Fit | Return both panes to the full field. The wheel zooms both panes together. Drag to pan. |
| **查看循环** · View first stream | Six frames alternate between network inputs and outputs, in order from the original input through D1, D2 and D3. |
| **导出结果** · Export | Save the images, numerical maps and run records together. |
| **重开导出** · Reopen | Open the last export without running inference again. Shift-click to choose another export folder. |

Three questions help interpret the results.

- **Did the run finish?** A completed run produces D1 and the response map. The archived CPU runs took approximately 9 min 28 s for filaments and 3 min 53 s for microtubules. These times cover backend processing only.
- **Did the example pass?** The plugin checks the response under the selected conditions, including a ±20% global gradient-gain band. Local attenuation or enhancement can still occur.
- **Is the model suitable for another dataset?** The example result cannot establish that. The research protocol evaluates checkpoints separately and can defer a decision even when the example passes.

## Exported files

Keep the whole export directory, including `files.sha256`. Reopening restores the comparison views and first stream. Open the numerical TIFFs separately in Fiji to measure a particular location.

| File | Use |
| --- | --- |
| `D1.tif` | Measure intensity in the 32-bit reconstruction. |
| `LRM.tif` | Inspect the full RGB response map. |
| `stability.tif` | Read local stability on a scale from 0 to 1. |
| `gradient_gain.tif` | Read the local gradient ratio relative to D1. A gain of 1 is neutral. |
| `structure_valid.tif` | Check whether the D1 gradient supports interpreting the gain. |
| `stream1_recursive_cycle.tif` | Inspect the six frames of the first stream at matched coordinates. |
| `evaluation.txt`, `plugin_decision.json` | Review the example checks and decision. |
| `trajectory_record.json` | Inspect the run summary. The export does not contain every raw state from all five streams. |

The BioSR export also includes `signed_log_gradient_gain.tif`, `mean_D1_D2_D3.tif` and `LRM_color_key.tif`.

**To revisit a suspected break**, note its pixel coordinates on D1. Check the same coordinates on the validity mask before reading gain and stability. Compare the input and D1, then follow that location through the first stream. A missing color in the web illustration may simply reflect the display mask.

## Data

Chang Qiao and Di Li, [BioSR v9](https://doi.org/10.6084/m9.figshare.13264793.v9), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). LD-SN2N produced the reconstruction, denoised image and overlays. See [NOTICE](../NOTICE) for source files, model permissions and third-party licenses.
