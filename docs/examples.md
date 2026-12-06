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

For BioSR, both views subtract 12 gray levels from the original 8-bit D1 display, with a lower limit of zero. The original image sets the overlay mask. Only the grayscale display changes. The simulation uses its original display.

To protect faint filaments within the multiscale support, we apply two lower bounds. For intensity v, the first is 0.62 × v × w, where w is the clipped result of multiplying a Gaussian-smoothed ramp by 2.25 (σ = 2 px, ramp from 0 at 20 to 1 at 42, clipped to [0, 1] before and after filtering). The second is 0.55 × v for pixels on supported runs of at least seven pixels with v ≥ 12 along a horizontal, vertical or diagonal line. We round to the nearest gray level. Faint, isolated signals can still disappear.

Before resizing, each selected pixel retains its original LRM RGB value. All other pixels use the grayscale display described above. The display mask does not modify the source TIFFs or scores. Use the full exported map and numerical arrays for measurements.

The BioSR crop begins at (32, 403) and spans approximately 940 × 388 source pixels. The simulation crop begins at (199, 540) and spans approximately 1650 × 681 pixels.

## Fiji window

![Released Fiji window showing D1 and LRM separately](images/fiji.png)

This offscreen rendering uses the released plugin and the completed simulation output. **对照输入** toggles the input. **查看循环** shows the first stream. **重开导出** reopens a saved result. A pass applies only to the selected example settings.

## Data

Chang Qiao and Di Li, [BioSR v9](https://doi.org/10.6084/m9.figshare.13264793.v9), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). LD-SN2N produced the reconstruction, denoised image and overlays. See [NOTICE](../NOTICE) for source files, model permissions and third-party licenses.
