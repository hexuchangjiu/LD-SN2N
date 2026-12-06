# Image notes

[Back to LD-SN2N](../README.md)

## BioSR microtubules

In this Loop–Drift example, nine measured phases from Cell_002, level 05, form the SIM reconstruction. The Fiji plugin produces D1 with `BioSR_MT.npz`, an SN2N model fine-tuned for 500 steps on paired exposures. LoopSN2N then probes that frozen model. Each feedback step models another exposure, reconstructs it with fairSIM and denoises it. The exposure model is specific to this demonstration.

![Denoised BioSR MT, with LRM added on the right](images/biosr-mt.png)

## Simulated filaments

The simulation uses a 2048 × 2048 field and the paired Gaussian challenge.

![Denoised filaments, with LRM added on the right](images/filaments.png)

## How to read the colors

![Structure from attenuation to enhancement, stability from low at bottom to high at top](images/lrm-key.png)

The horizontal axis encodes local structural change relative to D1. The calculation uses smoothed local gradient magnitude as a proxy for structure. For D1 through D3, the algorithm selects the earliest round whose ratio to D1 deviates farthest from 1. It then takes the natural logarithm of that ratio and clips the result to ±0.4 for display. A small spatial shift can also change this measure.

The vertical axis encodes response stability from 0 (bottom) to 1 (top). It combines the first departure from D1 with peak variance across streams. Compare lightness within the same example. A bright blue segment can show stable attenuation. Orange alone does not imply a more faithful reconstruction.

## Display method

Both crops use the D1 and LRM display buffers from release `a9e71b1`. The left 47% shows grayscale D1. The right side uses the identical coordinates and switches to exported LRM colors within a display mask. The mask intersects the project’s multiscale support estimate with D1 display values of at least 42 on the 0–255 scale. This additional cutoff is specific to these illustrations. It can leave dim structures uncolored.

Both BioSR views use the same display adjustment. It suppresses diffuse background while retaining more intensity along narrow, continuous ridges. Very faint or isolated features can disappear. Use the exported D1 for intensity or continuity measurements. The simulation display is unchanged.

For an 8-bit value v, the background subtraction is 30 levels up to v = 30, tapering smoothly to 12 levels at v = 86 and above. The transition uses smoothstep, S(t) = t²(3 − 2t) with t clipped to [0, 1]. The subtraction is 30 − 18 S((v − 30) / 56).

For pixels with v ≥ 8, the renderer tests 16 line orientations. At distances 2 through 8 pixels on each side, it compares the line to the brighter of two flanks 5 pixels away. It averages the clipped contrasts (difference minus 3, divided by 20, limited to [0, 1]) on each half and takes the smaller mean. The best orientation gives a score q. The renderer smooths S((q − 0.20) / 0.49) with a Gaussian (σ = 1.55 px), multiplies by 2.1 and clips to [0, 1] to obtain w. The displayed gray value is the larger of the background-subtracted intensity and w × max(v − 12, v / 2), rounded to the nearest integer. The adjustment does not add or interpolate filament pixels.

Before resizing, each selected pixel retains its original LRM RGB value. All other pixels use the grayscale display described above. The display mask does not modify the source TIFFs or scores. Use the full exported map and numerical arrays for measurements.

The BioSR crop begins at (32, 403) and spans approximately 940 × 388 source pixels. The simulation crop begins at (199, 540) and spans approximately 1650 × 681 pixels.

## Fiji window

![Released Fiji window showing D1 and LRM separately](images/fiji.png)

This offscreen rendering uses the released plugin and the completed simulation output. **对照输入** toggles the input. **查看循环** shows the first stream. **重开导出** reopens a saved result. A pass applies only to the selected example settings.

## Data

Chang Qiao and Di Li, [BioSR v9](https://doi.org/10.6084/m9.figshare.13264793.v9), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). LD-SN2N produced the reconstruction, denoised image and overlays. See [NOTICE](../NOTICE) for source files, model permissions and third-party licenses.
