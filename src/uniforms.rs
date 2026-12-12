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
}

