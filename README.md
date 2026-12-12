# hyperjulia

Interactive 2D and 3D slices through 4D Julia-type sets: the C^2 (z0,c) family,
quaternions (q^2 + bq + c) and tessarines (w^2 + bw + c). A nonzero b breaks the rotational
symmetry that makes classic quaternion Julia sets surfaces of revolution.

Plus the **hyperbulb**: a 4D Mandelbulb whose power map multiplies all three hyperspherical angles.
Its w = 0 slice is exactly the power-n Mandelbulb; tilting the slice into w shows new 4D structure.
And the **tessabulb**: a tessarine bulb. In idempotent (Hopf) coordinates
w = r(cos χ e^{iα}, sin χ e^{iβ}); the power multiplies α, β *and* the mixing angle χ, coupling the two
complex factors that plain tessarine powers keep separate.

Shading: orbit-trap colouring, soft shadows, ambient occlusion, Fresnel sky reflection.

## 3D renderer

Sphere tracing with three switchable distance estimates, so you can compare them:

- **classic** – scalar running derivative (Mandelbulb-style heuristic)
- **directional** – max over the slice-axis derivatives
- **gradient** – G/|∇G| from the full orbit Jacobian along the slice axes; correct for any
  slice orientation and non-conformal maps. Supports level sets G = λ (λ → 0 approaches the fractal).

Also: fudge (step multiplier), surface ε in pixels, max steps, a *steps* heatmap color mode,
cutaway plane (cut face shows the interior), render scale + reduced scale while moving.


    cargo run --release

## Controls (2D)

| Input | Action |
|---|---|
| drag / arrows | pan |
| scroll / `+` `=` `PgUp` / `-` `PgDn` | zoom |
| shift-drag, ctrl-drag / shift+arrows | tilt the slice into the hidden axes |
| right-click | orthogonal plane through that point (C^2: Mandelbrot <-> Julia) |
| `X` | orthogonal plane through the view center |
| `Space` | toggle auto-rotate |
| `R` | reset view |

3D: drag/arrows orbit, right-drag pans, scroll/± dolly, shift-drag/ctrl-drag tilt into the hidden axis,
`X` swaps the depth axis with the hidden axis, `C` centers, `F` frames the object.

Panels: **Presets** (Mandelbrot reset, c-/z₀-planes, axis-aligned slices), **Orientation in 4D**
(six plane-angle sliders), **Camera** (yaw/pitch/distance/target/FOV, Center, Frame), **Auto-rotate**
(independent speed per rotation plane, plus a camera turntable).

The side panel also has Reset, ± zoom buttons and a zoom slider; the zoom level is shown bottom-right.

Tests: `cargo test --release` (frame orthonormality + WGSL validation via naga).

## Automated flythrough videos

`flythrough` renders a zooming flyby of a hyperbulb slice without a window and pipes it to ffmpeg
(`sudo apt install ffmpeg`):

    cargo run --release --bin flythrough -- --seconds 30 --decades 3 --out fly.mp4
    cargo run --release --bin flythrough -- --help        # all options

To start from a view you like: in the app (Hyperbulb, 3D) press **Camera → Save view for flythrough**,
then add `--view view.txt`. The flythrough looks at the center of the screen to start.

How it works:
- **Pivoted motion** – the slice origin is kept on the focus point, so 4D slice rotations (`--tilt`) and camera
  drift (`--drift`) pivot about what you are looking at. Apparent motion is then the same at every zoom depth.
- **Detail seeking** – every few frames a cone of probe rays scores surface hits by roughness (spread of normals),
  openness and viewing angle; the gaze eases toward the best one (`--steer`).
- **Clearance** – the camera dollies in on a log-uniform schedule but holds whenever another wall comes closer than
  `--clearance` × view distance, then turns toward open space.
- Iterations grow with depth (`--iters`, `--iters-per-decade`). Zoom is limited to ~4–5 decades by f32 precision.

- **Breathing** – the slice slides back and forth along the hidden axis by `--breathe` × view distance
  (period `--breathe-period`), so it shrinks automatically as you zoom. Also available in the app (Auto-rotate panel).
- `--tessa` flies through the tessabulb instead of the hyperbulb (views saved from the app pick the right one).

Tips: `--ss 2` for supersampled final renders; `--seed N` for a different flight; lower `--tilt` for calmer slices.
