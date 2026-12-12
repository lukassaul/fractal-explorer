//! hyperjulia library: shared pieces used by the interactive app and the flythrough renderer.
pub mod cpu;
pub mod headless;
pub mod slice;
pub mod uniforms;

/// The fractal shader source (also embedded by the app).
pub const FRACTAL_WGSL: &str = include_str!("fractal.wgsl");
