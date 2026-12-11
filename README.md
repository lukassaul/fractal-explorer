# hyperjulia

Interactive 2D slices through 4D Julia-type sets (C^2 (z0,c) family, quaternions, tessarines).

    cargo run --release

## Controls

| Input | Action |
|---|---|
| drag / arrows | pan |
| scroll / `+` `=` `PgUp` / `-` `PgDn` | zoom |
| shift-drag, ctrl-drag / shift+arrows | tilt the slice into the hidden axes |
| right-click | orthogonal plane through that point (C^2: Mandelbrot <-> Julia) |
| `X` | orthogonal plane through the view center |
| `Space` | toggle auto-rotate |
| `R` | reset view |

The side panel also has Reset, ± zoom buttons and a zoom slider; the zoom level is shown bottom-right.

Tests: `cargo test --release` (frame orthonormality + WGSL validation via naga).
