//! GPU plumbing: the fractal shader renders into an offscreen texture at an adjustable
//! resolution (render scale), which is then upscaled into the egui viewport.

use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};

/// Target GPU time per submitted tile in the app (see `prepare`).
const TILE_BUDGET_MS: f64 = 25.0;

pub const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub use hyperjulia::uniforms::Uniforms;

struct Target {
    size: (u32, u32),
    view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
}

pub struct GpuResources {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    target: Option<Target>,
    px_per_ms: f64,
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        ..Default::default()
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

pub fn init(rs: &egui_wgpu::RenderState) {
    let device = &rs.device;

    // fractal pass
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("fractal"),
        source: wgpu::ShaderSource::Wgsl(hyperjulia::FRACTAL_WGSL.into()),
    });
    let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("fractal bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fractal bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
    });
    let pipeline = fullscreen_pipeline(device, "fractal", &shader, &bgl, OFFSCREEN_FORMAT);

    // blit pass
    let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("blit"),
        source: wgpu::ShaderSource::Wgsl(include_str!("blit.wgsl").into()),
    });
    let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("blit bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    let blit_pipeline = fullscreen_pipeline(device, "blit", &blit_shader, &blit_bgl, rs.target_format);
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("blit sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    rs.renderer.write().callback_resources.insert(GpuResources {
        pipeline,
        bind_group,
        ubuf,
        blit_pipeline,
        blit_bgl,
        sampler,
        target: None,
        px_per_ms: 500.0,
    });
}

pub struct FractalCallback {
    pub uniforms: Uniforms,
    pub size: (u32, u32),
}

impl egui_wgpu::CallbackTrait for FractalCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _sd: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &mut GpuResources = res.get_mut().unwrap();
        queue.write_buffer(&r.ubuf, 0, bytemuck::bytes_of(&self.uniforms));

        if r.target.as_ref().map(|t| t.size) != Some(self.size) {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("fractal target"),
                size: wgpu::Extent3d { width: self.size.0, height: self.size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: OFFSCREEN_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blit bg"),
                layout: &r.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&r.sampler) },
                ],
            });
            r.target = Some(Target { size: self.size, view, blit_bg });
        }

        // Draw the fractal in tiles sized from measured throughput (~TILE_BUDGET_MS each), each
        // submitted and finished separately: no single GPU job runs long enough to freeze the
        // desktop or trip the driver watchdog on integrated GPUs.
        let _ = encoder;
        let (w, h) = self.size;
        let (mut x0, mut y0) = (0u32, 0u32);
        let mut first = true;
        while y0 < h {
            let budget_px = (r.px_per_ms * TILE_BUDGET_MS).max(64.0) as u32;
            let (tw, th) = if budget_px >= w { (w - x0, (budget_px / w).clamp(1, h - y0)) } else { (budget_px.min(w - x0), 1) };
            let t0 = std::time::Instant::now();
            let target = r.target.as_ref().unwrap();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fractal tile") });
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fractal pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &target.view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: if first { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load },
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&r.pipeline);
                pass.set_bind_group(0, &r.bind_group, &[]);
                pass.set_scissor_rect(x0, y0, tw, th);
                pass.draw(0..3, 0..1);
            }
            queue.submit([enc.finish()]);
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            first = false;
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            r.px_per_ms = 0.6 * r.px_per_ms + 0.4 * ((tw * th) as f64 / dt.max(0.05));
            x0 += tw;
            if x0 >= w {
                x0 = 0;
                y0 += th;
            }
        }
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, rp: &mut wgpu::RenderPass<'static>, res: &egui_wgpu::CallbackResources) {
        let r: &GpuResources = res.get().unwrap();
        if let Some(t) = &r.target {
            rp.set_pipeline(&r.blit_pipeline);
            rp.set_bind_group(0, &t.blit_bg, &[]);
            rp.draw(0..3, 0..1);
        }
    }
}
