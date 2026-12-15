//! Windowless GPU renderer: draws the fractal shader into a texture and reads RGBA8 back.

use crate::uniforms::Uniforms;
use eframe::wgpu;

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
    view: wgpu::TextureView,
    tex: wgpu::Texture,
    readback: wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    padded_row: u32,
    pub adapter_name: String,
    /// running estimate of GPU throughput (pixels per millisecond) for time-budgeted tiles
    px_per_ms: std::cell::Cell<f64>,
}

impl Renderer {
    pub fn new(width: u32, height: u32) -> Self {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("no GPU adapter found");
        let adapter_name = format!("{} ({:?})", adapter.get_info().name, adapter.get_info().backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).expect("device");

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fractal"),
            source: wgpu::ShaderSource::Wgsl(crate::FRACTAL_WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fractal"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
        });
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("frame"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let padded_row = (width * 4).div_ceil(256) * 256;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            device,
            queue,
            pipeline,
            bind_group,
            ubuf,
            view,
            tex,
            readback,
            width,
            height,
            padded_row,
            adapter_name,
            px_per_ms: std::cell::Cell::new(500.0),
        }
    }

    /// Render one frame; returns tightly packed RGBA8 rows (top row first).
    ///
    /// GPU work is split into tiles sized from measured throughput so each submission takes about
    /// `budget_ms`, and after each tile the thread pauses so the renderer uses at most `duty` of the
    /// GPU. Integrated GPUs share the GPU with the desktop and cannot pre-empt a running draw, so
    /// long or back-to-back jobs freeze the screen (and very long ones trip the driver watchdog).
    pub fn render(&self, u: &Uniforms, budget_ms: f64, duty: f64) -> Vec<u8> {
        self.queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(u));
        let (w, h) = (self.width, self.height);
        let (mut x0, mut y0) = (0u32, 0u32);
        let mut first = true;
        while y0 < h {
            let budget_px = (self.px_per_ms.get() * budget_ms).max(64.0) as u32;
            let (tw, th) = if budget_px >= w {
                (w - x0, (budget_px / w).clamp(1, h - y0))
            } else {
                (budget_px.min(w - x0), 1)
            };
            let t0 = std::time::Instant::now();
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: if first { wgpu::LoadOp::Clear(wgpu::Color::BLACK) } else { wgpu::LoadOp::Load },
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                });
                p.set_pipeline(&self.pipeline);
                p.set_bind_group(0, &self.bind_group, &[]);
                p.set_scissor_rect(x0, y0, tw, th);
                p.draw(0..3, 0..1);
            }
            self.queue.submit([enc.finish()]);
            self.device.poll(wgpu::PollType::wait_indefinitely()).expect(
                "GPU device lost. If this keeps happening, lower --gpu-budget, --size or --iters, or use --shadows 0",
            );
            first = false;
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            let rate = (tw * th) as f64 / dt.max(0.05);
            self.px_per_ms.set(0.6 * self.px_per_ms.get() + 0.4 * rate);
            if duty < 1.0 {
                std::thread::sleep(std::time::Duration::from_secs_f64(dt * 1e-3 * (1.0 / duty.max(0.05) - 1.0)));
            }
            x0 += tw;
            if x0 >= w {
                x0 = 0;
                y0 += th;
            }
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.padded_row), rows_per_image: None },
            },
            wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mut out = Vec::with_capacity((self.width * self.height * 4) as usize);
        {
            let data = slice.get_mapped_range().unwrap();
            for row in data.chunks(self.padded_row as usize) {
                out.extend_from_slice(&row[..(self.width * 4) as usize]);
            }
        }
        self.readback.unmap();
        out
    }
}
