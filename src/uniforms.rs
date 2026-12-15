//! Uniform block shared by the app, the headless renderer and src/fractal.wgsl (layout must match).

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub origin: [f32; 4],
    pub a1: [f32; 4],
    pub a2: [f32; 4],
    pub a3: [f32; 4],
    pub cparam: [f32; 4],
    pub bparam: [f32; 4],
    pub view: [f32; 4],      // aspect, scale(2D), max_iter, algebra
    pub color: [f32; 4],     // shift, density, mode, edge strength
    pub misc: [f32; 4],      // target height px, dim, de_method, fudge
    pub cam_pos: [f32; 4],   // xyz, eps factor
    pub cam_fwd: [f32; 4],   // xyz, tan(fov/2)
    pub cam_right: [f32; 4], // xyz, max steps
    pub cam_up: [f32; 4],    // xyz, level lambda
    pub bound: [f32; 4],     // sphere center (slice coords), radius
    pub misc2: [f32; 4],     // clip on, clip axis, clip offset, -
    pub fx: [f32; 4],        // bulb power, bulb mandel mode, soft shadows, ambient occlusion
    pub origin_lo: [f32; 4], // origin - f32(origin): low part for double-float bulbs
    pub fx2: [f32; 4],       // high-precision (df64) bulbs on, -, -, -
}

/// Split f64 values into (hi, lo) f32 pairs.
pub fn split_hi_lo(v: [f64; 4]) -> ([f32; 4], [f32; 4]) {
    let hi = v.map(|x| x as f32);
    let lo = std::array::from_fn(|k| (v[k] - hi[k] as f64) as f32);
    (hi, lo)
}

