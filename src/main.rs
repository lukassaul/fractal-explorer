//! hyperjulia — interactive 2D slices through 4D Julia-type sets.
//!
//! Stage 1: C^2 (z0, c) family, quaternion and tessarine algebras, arbitrary slice planes
//! rotated freely in R^4. The GPU does all per-pixel work in `fractal.wgsl`.
//!
//! Controls (in the view):
//!   drag              pan within the slice plane
//!   scroll            zoom about the cursor
//!   shift + drag      tilt the plane into the hidden axes (rotations e0-e2, e1-e3)
//!   ctrl  + drag      tilt the other way              (rotations e0-e3, e1-e2)
//!   right-click       jump to the orthogonal plane through that point
//!                     (C^2: Mandelbrot plane <-> Julia plane of that c)
//!
//! Keyboard (see also the "Controls" section in the side panel):
//!   arrows            pan            shift + arrows   tilt into hidden axes
//!   + / =  / PgUp     zoom in        - / PgDn         zoom out
//!   X                 orthogonal plane through the view center
//!   Space             toggle auto-rotate
//!   R                 reset view

use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};

mod slice;
use slice::Frame4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    origin: [f32; 4],
    a1: [f32; 4],
    a2: [f32; 4],
    cparam: [f32; 4],
    view: [f32; 4],  // aspect, scale, max_iter, algebra
    color: [f32; 4], // shift, density, mode, edge strength
    misc: [f32; 4],  // viewport height px
}

#[derive(Clone, Copy, PartialEq)]
enum Algebra {
    C2,
    Quaternion,
    Tessarine,
}

impl Algebra {
    fn id(self) -> f32 {
        match self {
            Algebra::C2 => 0.0,
            Algebra::Quaternion => 1.0,
            Algebra::Tessarine => 2.0,
        }
    }
    fn axis_names(self) -> [&'static str; 4] {
        match self {
            Algebra::C2 => ["Re z0", "Im z0", "Re c", "Im c"],
            Algebra::Quaternion => ["1", "i", "j", "k"],
            Algebra::Tessarine => ["1", "i", "j", "ij"],
        }
    }
}

struct App {
    algebra: Algebra,
    frame: Frame4,
    origin: [f64; 4],
    scale: f64,
    cparam: [f32; 4],
    max_iter: u32,
    shift: f32,
    density: f32,
    mode: u32,
    edge: f32,
    spin: bool,
    spin_plane: (usize, usize),
    spin_speed: f32,
}

struct GpuResources {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    ubuf: wgpu::Buffer,
}

struct FractalCallback {
    uniforms: Uniforms,
}

impl egui_wgpu::CallbackTrait for FractalCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _sd: &egui_wgpu::ScreenDescriptor,
        _enc: &mut wgpu::CommandEncoder,
        res: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let r: &GpuResources = res.get().unwrap();
        queue.write_buffer(&r.ubuf, 0, bytemuck::bytes_of(&self.uniforms));
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        rp: &mut wgpu::RenderPass<'static>,
        res: &egui_wgpu::CallbackResources,
    ) {
        let r: &GpuResources = res.get().unwrap();
        rp.set_pipeline(&r.pipeline);
        rp.set_bind_group(0, &r.bind_group, &[]);
        rp.draw(0..3, 0..1);
    }
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        let rs = cc.wgpu_render_state.as_ref().expect("wgpu backend required");
        let device = &rs.device;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fractal"),
            source: wgpu::ShaderSource::Wgsl(include_str!("fractal.wgsl").into()),
        });
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl"),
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
            label: Some("bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl"),
            bind_group_layouts: &[Some(&bgl)],
            ..Default::default()
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fractal"),
            layout: Some(&layout),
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
                targets: &[Some(rs.target_format.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        rs.renderer
            .write()
            .callback_resources
            .insert(GpuResources { pipeline, bind_group, ubuf });

        let mut app = Self {
            algebra: Algebra::C2,
            frame: Frame4::identity(),
            origin: [0.0; 4],
            scale: 1.5,
            cparam: [-0.2, 0.0, 0.8, 0.0],
            max_iter: 200,
            shift: 0.0,
            density: 0.03,
            mode: 2,
            edge: 1.0,
            spin: false,
            spin_plane: (0, 2),
            spin_speed: 0.2,
        };
        app.preset_mandelbrot();
        app
    }

    // ---- presets (meaningful for C^2; generic coordinate planes otherwise) ----
    fn preset_mandelbrot(&mut self) {
        // c-plane at z0 = 0
        self.frame = Frame4::from_axes([2, 3, 0, 1]);
        self.origin = [0.0, 0.0, -0.6, 0.0];
        self.scale = 1.5;
    }
    fn preset_julia(&mut self, c: [f64; 2]) {
        // z0-plane at fixed c
        self.frame = Frame4::from_axes([0, 1, 2, 3]);
        self.origin = [0.0, 0.0, c[0], c[1]];
        self.scale = 1.6;
    }

    fn reset_view(&mut self) {
        self.spin = false;
        match self.algebra {
            Algebra::C2 => self.preset_mandelbrot(),
            _ => {
                self.frame = Frame4::identity();
                self.origin = [0.0; 4];
                self.scale = 1.6;
            }
        }
    }

    /// Magnification relative to the default view (scale 1.5).
    fn zoom(&self) -> f64 {
        1.5 / self.scale
    }

    fn pan(&mut self, ds: f64, dt: f64) {
        let a1 = self.frame.col(0);
        let a2 = self.frame.col(1);
        for k in 0..4 {
            self.origin[k] += self.scale * (ds * a1[k] + dt * a2[k]);
        }
    }

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return; // typing into a field
        }
        use egui::Key;
        let (dt, shift, down, pressed) = ctx.input(|i| {
            let down = |k: Key| i.key_down(k);
            (
                i.stable_dt.min(0.1) as f64,
                i.modifiers.shift,
                [
                    down(Key::ArrowLeft),
                    down(Key::ArrowRight),
                    down(Key::ArrowUp),
                    down(Key::ArrowDown),
                    down(Key::Plus) || down(Key::Equals) || down(Key::PageUp),
                    down(Key::Minus) || down(Key::PageDown),
                ],
                [i.key_pressed(Key::R), i.key_pressed(Key::Space), i.key_pressed(Key::X)],
            )
        });
        let [l, r, u, d, zin, zout] = down;
        let h = (r as i32 - l as i32) as f64;
        let v = (u as i32 - d as i32) as f64;
        if shift {
            self.frame.rotate(0, 2, h * 0.8 * dt);
            self.frame.rotate(1, 3, v * 0.8 * dt);
        } else {
            self.pan(h * 0.8 * dt, v * 0.8 * dt);
        }
        if zin {
            self.scale *= (-1.5 * dt).exp();
        }
        if zout {
            self.scale *= (1.5 * dt).exp();
        }
        if down.iter().any(|&b| b) {
            ctx.request_repaint();
        }
        if pressed[0] {
            self.reset_view();
        }
        if pressed[1] {
            self.spin = !self.spin;
        }
        if pressed[2] {
            self.frame.swap_planes();
        }
    }

    fn world_at(&self, rect: egui::Rect, pos: egui::Pos2) -> [f64; 4] {
        let (s, t) = screen_st(rect, pos);
        let a1 = self.frame.col(0);
        let a2 = self.frame.col(1);
        std::array::from_fn(|k| self.origin[k] + self.scale * (s * a1[k] + t * a2[k]))
    }

    fn handle_input(&mut self, rect: egui::Rect, resp: &egui::Response, ui: &egui::Ui) {
        let mods = ui.input(|i| i.modifiers);
        let h = rect.height() as f64;

        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            let (dx, dy) = (d.x as f64 / h * 2.0, -(d.y as f64) / h * 2.0);
            if mods.shift {
                self.frame.rotate(0, 2, -dx * 1.5);
                self.frame.rotate(1, 3, -dy * 1.5);
            } else if mods.ctrl || mods.command {
                self.frame.rotate(0, 3, -dx * 1.5);
                self.frame.rotate(1, 2, -dy * 1.5);
            } else {
                let a1 = self.frame.col(0);
                let a2 = self.frame.col(1);
                for k in 0..4 {
                    self.origin[k] -= self.scale * (dx * a1[k] + dy * a2[k]);
                }
            }
        }

        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
            if scroll != 0.0 {
                if let Some(pos) = resp.hover_pos() {
                    let before = self.world_at(rect, pos);
                    self.scale *= (-scroll * 0.0025).exp();
                    let after = self.world_at(rect, pos);
                    for k in 0..4 {
                        self.origin[k] += before[k] - after[k];
                    }
                }
            }
        }

        if resp.secondary_clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                // jump to the orthogonal plane through the clicked point
                self.origin = self.world_at(rect, pos);
                self.frame.swap_planes();
            }
        }
    }

    fn uniforms(&self, rect: egui::Rect, ppp: f32) -> Uniforms {
        let f = |v: [f64; 4]| v.map(|x| x as f32);
        Uniforms {
            origin: f(self.origin),
            a1: f(self.frame.col(0)),
            a2: f(self.frame.col(1)),
            cparam: self.cparam,
            view: [
                rect.width() / rect.height(),
                self.scale as f32,
                self.max_iter as f32,
                self.algebra.id(),
            ],
            color: [self.shift, self.density, self.mode as f32, self.edge],
            misc: [rect.height() * ppp, 0.0, 0.0, 0.0],
        }
    }

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("hyperjulia");
        ui.horizontal(|ui| {
            if ui.button("⟲ Reset view").on_hover_text("R").clicked() {
                self.reset_view();
            }
            if ui.button("⊥ Orthogonal").on_hover_text("X: swap to the orthogonal plane through the view center").clicked() {
                self.frame.swap_planes();
            }
        });
        ui.horizontal(|ui| {
            ui.label("Zoom");
            if ui.button("−").clicked() {
                self.scale *= 2.0;
            }
            if ui.button("+").clicked() {
                self.scale *= 0.5;
            }
            let mut lz = self.zoom().log10();
            if ui
                .add(egui::Slider::new(&mut lz, -1.0..=5.0).custom_formatter(|v, _| format!("{:.3e}×", 10f64.powf(v))))
                .changed()
            {
                self.scale = 1.5 / 10f64.powf(lz);
            }
        });

        egui::CollapsingHeader::new("Controls").default_open(false).show(ui, |ui| {
            egui::Grid::new("help").striped(true).show(ui, |ui| {
                for (k, v) in [
                    ("drag", "pan"),
                    ("scroll", "zoom at cursor"),
                    ("shift / ctrl + drag", "tilt into hidden axes"),
                    ("right-click", "orthogonal plane through point"),
                    ("arrows", "pan"),
                    ("shift + arrows", "tilt into hidden axes"),
                    ("+  =  PgUp", "zoom in"),
                    ("-  PgDn", "zoom out"),
                    ("X", "orthogonal plane through center"),
                    ("Space", "toggle auto-rotate"),
                    ("R", "reset view"),
                ] {
                    ui.monospace(k);
                    ui.label(v);
                    ui.end_row();
                }
            });
        });
        ui.separator();

        ui.label("Algebra");
        let before = self.algebra;
        ui.radio_value(&mut self.algebra, Algebra::C2, "C² family  (z₀, c)");
        ui.radio_value(&mut self.algebra, Algebra::Quaternion, "Quaternion  q²+c");
        ui.radio_value(&mut self.algebra, Algebra::Tessarine, "Tessarine  w²+c");
        if self.algebra != before {
            match self.algebra {
                Algebra::C2 => self.preset_mandelbrot(),
                _ => {
                    self.frame = Frame4::identity();
                    self.origin = [0.0; 4];
                    self.scale = 1.6;
                }
            }
        }

        ui.separator();
        if self.algebra == Algebra::C2 {
            ui.horizontal(|ui| {
                if ui.button("Mandelbrot plane").clicked() {
                    self.preset_mandelbrot();
                }
                if ui.button("Julia plane").clicked() {
                    let c = [self.origin[2], self.origin[3]];
                    self.preset_julia(c);
                }
            });
            ui.small("Right-click swaps to the orthogonal plane through the clicked point.");
        } else {
            ui.label("c (4 components)");
            let names = self.algebra.axis_names();
            for k in 0..4 {
                ui.add(egui::Slider::new(&mut self.cparam[k], -1.5..=1.5).text(names[k]));
            }
            if ui.button("Reset slice").clicked() {
                self.frame = Frame4::identity();
                self.origin = [0.0; 4];
                self.scale = 1.6;
            }
        }

        ui.separator();
        ui.label("Slice origin");
        let names = self.algebra.axis_names();
        for k in 0..4 {
            ui.add(egui::DragValue::new(&mut self.origin[k]).speed(self.scale * 0.01).prefix(format!("{}: ", names[k])));
        }

        ui.separator();
        ui.label("Slice plane (columns a₁, a₂)");
        egui::Grid::new("frame").striped(true).show(ui, |ui| {
            ui.label("");
            ui.label("a₁");
            ui.label("a₂");
            ui.end_row();
            for k in 0..4 {
                ui.label(names[k]);
                ui.monospace(format!("{:+.3}", self.frame.col(0)[k]));
                ui.monospace(format!("{:+.3}", self.frame.col(1)[k]));
                ui.end_row();
            }
        });
        ui.small("shift-drag / ctrl-drag tilts the plane into the hidden axes.");

        ui.separator();
        ui.checkbox(&mut self.spin, "Auto-rotate");
        ui.horizontal(|ui| {
            ui.label("plane");
            egui::ComboBox::from_id_salt("spin")
                .selected_text(format!("e{}–e{}", self.spin_plane.0, self.spin_plane.1))
                .show_ui(ui, |ui| {
                    for (i, j) in [(0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3)] {
                        ui.selectable_value(&mut self.spin_plane, (i, j), format!("e{i}–e{j}"));
                    }
                });
        });
        ui.add(egui::Slider::new(&mut self.spin_speed, -1.0..=1.0).text("speed"));

        ui.separator();
        ui.add(egui::Slider::new(&mut self.max_iter, 10..=5000).logarithmic(true).text("max iter"));
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.mode, 0, "smooth");
            ui.selectable_value(&mut self.mode, 1, "DE edges");
            ui.selectable_value(&mut self.mode, 2, "both");
        });
        ui.add(egui::Slider::new(&mut self.density, 0.001..=0.5).logarithmic(true).text("color density"));
        ui.add(egui::Slider::new(&mut self.shift, 0.0..=1.0).text("color shift"));
        ui.add(egui::Slider::new(&mut self.edge, 0.05..=5.0).logarithmic(true).text("edge sharpness"));

        ui.separator();
        ui.small("f32 precision: detail breaks down past ~1e-5 scale (deep zoom comes in stage 3).");
    }
}

fn screen_st(rect: egui::Rect, pos: egui::Pos2) -> (f64, f64) {
    let c = rect.center();
    let h = rect.height() as f64 * 0.5;
    ((pos.x - c.x) as f64 / h, -(pos.y - c.y) as f64 / h)
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        egui::Panel::left("controls").resizable(true).default_size(280.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
        });

        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            self.handle_input(rect, &resp, ui);
            self.handle_keys(&ctx);

            if self.spin {
                let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
                self.frame.rotate(self.spin_plane.0, self.spin_plane.1, self.spin_speed as f64 * dt);
                ctx.request_repaint();
            }
            self.frame.reorthonormalize();

            let u = self.uniforms(rect, ctx.pixels_per_point());
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, FractalCallback { uniforms: u }));

            ui.painter().text(
                rect.right_bottom() + egui::vec2(-8.0, -8.0),
                egui::Align2::RIGHT_BOTTOM,
                format!("zoom {:.3e}×", self.zoom()),
                egui::FontId::monospace(13.0),
                egui::Color32::from_white_alpha(220),
            );

            // HUD: world coordinate under the cursor
            if let Some(pos) = resp.hover_pos() {
                let w = self.world_at(rect, pos);
                let names = self.algebra.axis_names();
                let txt = (0..4).map(|k| format!("{} {:+.6}", names[k], w[k])).collect::<Vec<_>>().join("   ");
                ui.painter().text(
                    rect.left_bottom() + egui::vec2(8.0, -8.0),
                    egui::Align2::LEFT_BOTTOM,
                    txt,
                    egui::FontId::monospace(12.0),
                    egui::Color32::from_white_alpha(200),
                );
            }
        });
    }
}

fn main() -> eframe::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1400.0, 900.0]).with_title("hyperjulia"),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native("hyperjulia", opts, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}
