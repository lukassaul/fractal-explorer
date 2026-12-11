# hyperjulia

Interactive 2D slices through 4D Julia-type sets (C^2 (z0,c) family, quaternions, tessarines).

    cargo run --release

Controls: drag = pan, scroll = zoom, shift/ctrl-drag = tilt the slice into the hidden axes,
right-click = jump to the orthogonal plane through that point (C^2: Mandelbrot <-> Julia).

Tests: `cargo test --release` (frame orthonormality + WGSL validation via naga).
