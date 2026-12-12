//! Headless render of the fractal shader to a PPM (for testing without a window).
//! usage: cargo run --release --example headless -- <out.ppm> <algebra 0|1|2> <dim 2|3> <de 0|1|2> <fudge> <mode>
use eframe::wgpu;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).cloned().unwrap_or("out.ppm".into());
    let alg: f32 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let dim: f32 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(3.0);
    let dem: f32 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(2.0);
    let fudge: f32 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let mode: f32 = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(2.0);
    let bq: f32 = a.get(7).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let tilt: f32 = a.get(8).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let (w, h) = (512u32, 340u32);

    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::all(), ..wgpu::InstanceDescriptor::new_without_display_handle() });
    let adapter = pollster::block_on(inst.request_adapter(&Default::default())).expect("adapter");
    eprintln!("adapter: {:?}", adapter.get_info());
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();

    // camera (yaw .6, pitch .35, dist 4.5, target 0)
    let (yaw, pitch, dist) = (0.6f32, 0.5f32, if alg == 3.0 { 3.0f32 } else { 4.0 });
    let off = [pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()];
    let pos = off.map(|x| x * dist);
    let fwd = off.map(|x| -x);
    let cr = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let nz = |a: [f32; 3]| { let n = (a[0]*a[0]+a[1]*a[1]+a[2]*a[2]).sqrt(); a.map(|x| x / n) };
    let right = nz(cr(fwd, [0.0, 1.0, 0.0]));
    let up = cr(right, fwd);
    let (cparam, origin, a1, a2, a3, maxit, radius) = if alg == 3.0 {
        ([0.0; 4], [0.0; 4], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, tilt.cos(), tilt.sin()], 12.0, 2.0)
    } else if alg == 0.0 {
        ([0.0; 4], [0.0; 4], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], 60.0, 2.9)
    } else {
        ([-0.2, 0.8, 0.0, 0.0], [0.0; 4], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], 24.0, 2.2)
    };
    let u: [[f32; 4]; 16] = [
        origin, a1, a2, a3, cparam, [0.0, 0.0, bq, 0.0],
        [w as f32 / h as f32, 1.5, maxit, alg],
        [0.0, 0.03, mode, 1.0],
        [h as f32, dim, dem, fudge],
        [pos[0], pos[1], pos[2], 1.0],
        [fwd[0], fwd[1], fwd[2], (22.5f32).to_radians().tan()],
        [right[0], right[1], right[2], 300.0],
        [up[0], up[1], up[2], 0.0],
        [0.0, 0.0, 0.0, radius],
        [0.0, 2.0, 0.0, 0.0],
        [8.0, 1.0, 1.0, 1.0],
    ];
    use wgpu::util::DeviceExt;
    let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&u), usage: wgpu::BufferUsages::UNIFORM });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(include_str!("../src/fractal.wgsl").into()) });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None, layout: None,
        vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())] }),
        primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }] });
    let tex = device.create_texture(&wgpu::TextureDescriptor { label: None, size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[] });
    let view = tex.create_view(&Default::default());
    let rb = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (w * h * 4) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor { label: None, color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, resolve_target: None, depth_slice: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })], ..Default::default() });
        p.set_pipeline(&pipeline); p.set_bind_group(0, &bg, &[]); p.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &rb, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None } }, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 });
    queue.submit([enc.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = rb.slice(..).get_mapped_range().unwrap();
    let mut ppm = format!("P6 {w} {h} 255\n").into_bytes();
    for px in data.chunks(4) { ppm.extend_from_slice(&px[..3]); }
    std::fs::write(&out, ppm).unwrap();
}
