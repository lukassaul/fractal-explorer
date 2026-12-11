// Upscales the offscreen fractal target into the egui viewport.
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;

struct VO {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VO {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    var o: VO;
    o.pos = vec4f(p[i], 0.0, 1.0);
    o.uv = vec2f(0.5 * p[i].x + 0.5, 0.5 - 0.5 * p[i].y);
    return o;
}

@fragment
fn fs(in: VO) -> @location(0) vec4f {
    return textureSample(tex, smp, in.uv);
}
