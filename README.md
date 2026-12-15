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

`flythrough` renders a paced, four-act flyby of a hyperbulb or tessabulb without a window and pipes it to
ffmpeg (`sudo apt install ffmpeg`):

    cargo run --release --bin flythrough -- --out fly.mp4                 # 90 s, all four phases
    cargo run --release --bin flythrough -- --tessa --out tessa.mp4
    cargo run --release --bin flythrough -- --size 640x360 --fps 15 --out preview.mp4   # quick preview
    cargo run --release --bin flythrough -- --help

Phases (`--phases 15,15,20,40` seconds, blended into each other):
1. **Establish** – far away, whole object in frame, slow orbit (`--orbit`), visible breathing (`--breathe-far`).
2. **Approach** – keep orbiting while easing in until the surface fills the view.
3. **Surface flight** – terrain-following glide: hold an altitude above the nearest wall (`--altitude`), fly
   forward along the tangent (`--speed`), heading wanders (`--turn`) and banks toward detail, camera looks
   forward-and-down (`--look-down`).
4. **Dive** – altitude decays by `--decades` powers of ten; probe rays prefer holes and tubes (`--cavity`).
   Because altitude is the distance to the nearest wall, the camera centres itself inside tubes.

All motion is scale-invariant: slice tilts (`--tilt`) and camera drift pivot about the focus point, breathing
(`--breathe` × view distance) and glide speed are proportional to the current altitude.

**Tips tour** (`--tour tips`, six phases `--phases 6,8,14,10,14,10`): establish, find the outermost tip and
approach it, circle it while spiralling in (`--circle`), seek the highest-contrast branching structure nearby, dive
into holes, then skim the surface:

    cargo run --release --bin flythrough -- --tour tips --tessa --slice 0,0,0.6 --still \
        --color-cycle 0.01 --decades 2.5 --cavity 1.0 --out tips.mp4

The tessabulb reaches the f32 precision floor around 1e-4, so keep its dives to ~2.5 decades.

To start from a view you like: in the app (hyperbulb or tessabulb, 3D) press **Camera → Save view for
flythrough**, then add `--view view.txt` (starts at the surface flight: phases default to 0,0,10,40).

Iterations grow with depth (`--iters`, `--iters-per-decade`).

**Precision.** Bulbs with integer power can run in double-float (~48-bit) arithmetic on any GPU
(`--precision auto|single|double`, app: 3D renderer → precision). The bulb powers are evaluated without
trigonometry (Chebyshev polynomials of cosines taken from coordinates), so only +, ×, ÷, √ are needed.
`auto` switches to double-float below altitude 3e-3; it is several times slower, so it only kicks in deep.

Diagnostics: `FLY_CPU_AT=<frame>` also renders that frame on the CPU in f64 for comparison,
`FLY_GREY=1` renders plain grey geometry, `--render-iters N` adds render-only iterations.

Calm, deep tessabulb flight on an intermediate slice, no breathing, slowly cycling colours:

    cargo run --release --bin flythrough -- --tessa --slice 0,0,0.6 --still --color-cycle 0.01 \
        --decades 4 --cavity 1.0 --phases 15,15,30,60 --out tessa_deep.mp4

`--no-breathe` turns breathing off, `--still` also freezes the 4D slice tilt, `--exposure` sets brightness,
`--fudge` lowers the ray step for fewer artifacts.

GPU sharing: frames render in tiles sized to `--gpu-budget` ms (default 40) with pauses so the renderer uses at
most `--gpu-duty` of the GPU (default 0.8). On integrated GPUs this keeps the desktop responsive; lower either
value if the machine still stutters.
Tips: `--ss 2` for supersampled final renders; `--seed N` for a different flight.

## Website

`docs/` is a GitHub Pages site (Settings → Pages → Deploy from branch → `main` / `/docs`).
Add clips with `docs/make_web_clip.sh render.mp4 name [width] [crf]`, which writes a small web encode and a poster
to `docs/media/`. Keep clips to a few MB each: Pages sites are limited to 1 GB in total.
