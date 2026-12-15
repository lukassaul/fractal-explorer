//! hyperjulia — interactive 2D and 3D slices through 4D Julia-type sets.
//!
//! Algebras: C^2 (z0, c) family, quaternions (q^2 + b q + c), tessarines (w^2 + b w + c).
//! A slice is an orthonormal frame in R^4 (src/slice.rs): columns 0,1 span the 2D view,
//! columns 0,1,2 span the 3D view, the rest are hidden directions you can tilt into.
//! All per-pixel work (escape time, Jacobian-based distance estimates, sphere tracing)
//! is in src/fractal.wgsl. See the "Controls" section in the side panel or README.md.

use eframe::egui;

mod gpu;
use gpu::{FractalCallback, Uniforms};
use hyperjulia::slice::Frame4;

#[derive(Clone, Copy, PartialEq)]
enum Algebra {
    C2,
    Quaternion,
    Tessarine,
    Bulb,
    TessaBulb,
}

impl Algebra {
    fn is_bulb(self) -> bool {
        matches!(self, Algebra::Bulb | Algebra::TessaBulb)
    }
    fn id(self) -> f32 {
        match self {
            Algebra::C2 => 0.0,
            Algebra::Quaternion => 1.0,
            Algebra::Tessarine => 2.0,
            Algebra::Bulb => 3.0,
            Algebra::TessaBulb => 4.0,
        }
    }
    fn axis_names(self) -> [&'static str; 4] {
        match self {
            Algebra::C2 => ["Re z0", "Im z0", "Re c", "Im c"],
            Algebra::Quaternion => ["1", "i", "j", "k"],
            Algebra::Tessarine => ["1", "i", "j", "ij"],
            Algebra::Bulb => ["x", "y", "z", "w"],
            Algebra::TessaBulb => ["1", "i", "j", "ij"],
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Dim {
    D2,
    D3,
}

struct Camera {
    yaw: f64,
    pitch: f64,
    dist: f64,
    target: [f64; 3],
    fov_deg: f32,
}

impl Camera {
    fn default_view() -> Self {
        Self { yaw: 0.6, pitch: 0.35, dist: 5.0, target: [0.0; 3], fov_deg: 45.0 }
    }
    /// (position, forward, right, up) in slice coordinates.
    fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let off = [cp * sy, sp, cp * cy];
        let pos = std::array::from_fn(|k| self.target[k] + self.dist * off[k]);
        let fwd = off.map(|x| -x);
        let right = normalize(cross(fwd, [0.0, 1.0, 0.0]));
        let up = cross(right, fwd);
        (pos, fwd, right, up)
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn normalize(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-300);
    a.map(|x| x / n)
}
fn norm4(v: [f32; 4]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}
fn f4(v: [f64; 4]) -> [f32; 4] {
    v.map(|x| x as f32)
}
fn f3w(v: [f64; 3], w: f32) -> [f32; 4] {
    [v[0] as f32, v[1] as f32, v[2] as f32, w]
}

struct App {
    dim: Dim,
    algebra: Algebra,
    /// Orientation = base frame rotated by `angles` in the six coordinate planes of its columns.
    base: Frame4,
    angles: [f64; 6],
    origin: [f64; 4],
    scale: f64,
    cam: Camera,
    cparam: [f32; 4],
    bparam: [f32; 4],
    max_iter: u32,
    // color
    shift: f32,
    density: f32,
    mode: u32,
    edge: f32,
    // 3D renderer
    de_method: u32,
    fudge: f32,
    eps_factor: f32,
    max_steps: u32,
    level: f32,
    power: f32,
    bulb_mandel: bool,
    shadows: bool,
    ao: bool,
    exposure: f32,
    /// 0 = single precision, 1 = auto (double-float when zoomed in), 2 = always double-float
    precision: u32,
    clip_on: bool,
    clip_axis: u32,
    clip_offset: f32,
    // performance
    render_scale: f32,
    interactive_scale: f32,
    interacting: bool,
    // animation
    status: String,
    spin: bool,
    breathe_amp: f32,
    breathe_period: f32,
    breathe_phase: f64,
    spin_speeds: [f32; 6],
    turntable: f32,
}

/// Rotation planes between frame columns, in the order of `App::angles`.
const PLANES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

fn plane_label(dim: Dim, k: usize) -> String {
    let n: [&str; 4] = match dim {
        Dim::D2 => ["x", "y", "h₁", "h₂"],
        Dim::D3 => ["x", "y", "depth", "w"],
    };
    let (i, j) = PLANES[k];
    format!("{} ↔ {}", n[i], n[j])
}

fn wrap_angle(a: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    (a + std::f64::consts::PI).rem_euclid(tau) - std::f64::consts::PI
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Self {
        gpu::init(cc.wgpu_render_state.as_ref().expect("wgpu backend required"));
        let mut app = Self {
            dim: Dim::D2,
            algebra: Algebra::C2,
            base: Frame4::identity(),
            angles: [0.0; 6],
            origin: [0.0; 4],
            scale: 1.5,
            cam: Camera::default_view(),
            cparam: [-0.2, 0.0, 0.8, 0.0],
            bparam: [0.0; 4],
            max_iter: 200,
            shift: 0.0,
            density: 0.03,
            mode: 2,
            edge: 1.0,
            de_method: 2,
            fudge: 1.0,
            eps_factor: 1.0,
            max_steps: 200,
            level: 0.0,
            power: 8.0,
            bulb_mandel: true,
            shadows: false,
            ao: true,
            exposure: 1.4,
            precision: 1,
            clip_on: false,
            clip_axis: 2,
            clip_offset: 0.0,
            render_scale: 1.0,
            interactive_scale: 0.5,
            interacting: false,
            status: String::new(),
            spin: false,
            breathe_amp: 0.0,
            breathe_period: 6.0,
            breathe_phase: 0.0,
            spin_speeds: [0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
            turntable: 0.0,
        };
        app.reset_view();
        app
    }

    // ---------- orientation ----------
    fn fr(&self) -> Frame4 {
        let mut f = self.base;
        for (k, &(i, j)) in PLANES.iter().enumerate() {
            if self.angles[k] != 0.0 {
                f.rotate(i, j, self.angles[k]);
            }
        }
        f
    }
    fn set_base(&mut self, f: Frame4) {
        self.base = f;
        self.angles = [0.0; 6];
    }
    /// Fold the angles into the base (needed before discrete swaps).
    fn bake(&mut self) {
        let f = self.fr();
        self.set_base(f);
        self.base.reorthonormalize();
    }
    fn rot(&mut self, i: usize, j: usize, theta: f64) {
        let (a, b, sgn) = if i < j { (i, j, 1.0) } else { (j, i, -1.0) };
        let k = PLANES.iter().position(|&p| p == (a, b)).unwrap();
        self.angles[k] = wrap_angle(self.angles[k] + sgn * theta);
    }
    fn swap_view_planes(&mut self) {
        self.bake();
        match self.dim {
            Dim::D2 => self.base.swap_planes(),
            Dim::D3 => self.base.swap_cols(2, 3),
        }
    }

    /// Bounding sphere of the filled set within the current 3-slice: (center, radius).
    fn bound(&self) -> Option<([f64; 3], f64)> {
        let f = self.fr();
        let a: [[f64; 4]; 3] = [f.col(0), f.col(1), f.col(2)];
        let r4 = self.bound_radius();
        let proj: [f64; 3] = std::array::from_fn(|k| (0..4).map(|i| self.origin[i] * a[k][i]).sum());
        let o2: f64 = self.origin.iter().map(|x| x * x).sum();
        let perp2 = o2 - proj.iter().map(|x| x * x).sum::<f64>();
        let rad2 = r4 * r4 - perp2;
        (rad2 > 0.0).then(|| (proj.map(|x| -x), rad2.sqrt()))
    }

    fn center_camera(&mut self) {
        if let Some((c, _)) = self.bound() {
            self.cam.target = c;
        }
    }
    fn frame_object(&mut self) {
        if let Some((c, r)) = self.bound() {
            self.cam.target = c;
            let half = (self.cam.fov_deg.to_radians() * 0.5).tan().max(0.05) as f64;
            self.cam.dist = 0.75 * r / half;
        }
    }

    /// Axis-aligned 3-slice showing the three axes other than `drop` (hidden axis = drop).
    fn preset_axes(&mut self, drop: usize) {
        let mut ax: Vec<usize> = (0..4).filter(|&k| k != drop).collect();
        ax.push(drop);
        self.set_base(Frame4::from_axes([ax[0], ax[1], ax[2], ax[3]]));
        self.origin = [0.0; 4];
        self.cam = Camera::default_view();
        self.frame_object();
    }

    /// Everything back to the classic Mandelbrot set (C^2 family, c-plane, z0 = 0).
    fn preset_mandelbrot_full(&mut self) {
        self.algebra = Algebra::C2;
        self.default_iters();
        self.spin = false;
        self.preset_mandelbrot();
        self.cam = Camera::default_view();
        if self.dim == Dim::D3 {
            self.origin = [0.0; 4];
            self.cam.target = [-0.6, 0.0, 0.0];
            self.cam.dist = 4.5;
        }
    }

    /// Write the current 3D view to view.txt for `flythrough --view view.txt`.
    fn save_view(&mut self) {
        let f = self.fr();
        let (pos, _, _, _) = self.cam.basis();
        let j = |v: &[f64]| v.iter().map(|x| format!("{x:.17e}")).collect::<Vec<_>>().join(" ");
        let cols: Vec<f64> = (0..4).flat_map(|k| f.col(k)).collect();
        let txt = format!(
            "algebra {}\npower {}\nmandel {}\nc {}\norigin {}\nframe {}\ncampos {}\ncamtarget {}\n",
            self.algebra.id(),
            self.power,
            self.bulb_mandel as u32,
            j(&self.cparam.map(|x| x as f64)),
            j(&self.origin),
            j(&cols),
            j(&pos),
            j(&self.cam.target),
        );
        self.status = match std::fs::write("view.txt", txt) {
            Ok(()) => format!(
                "saved view.txt — run:\ncargo run --release --bin flythrough -- --view view.txt"
            ),
            Err(e) => format!("could not save view.txt: {e}"),
        };
    }

    /// Classic power-8 Mandelbulb: the w = 0 slice of the hyperbulb.
    fn preset_mandelbulb(&mut self) {
        if !self.algebra.is_bulb() {
            self.algebra = Algebra::Bulb;
        }
        self.power = 8.0;
        self.bulb_mandel = true;
        self.dim = Dim::D3;
        self.mode = 4;
        self.default_iters();
        self.spin = false;
        self.set_base(Frame4::identity());
        self.origin = [0.0; 4];
        self.cam = Camera::default_view();
        self.cam.pitch = 0.5;
        self.cam.dist = 3.2;
    }

    // ---------- presets ----------
    fn preset_mandelbrot(&mut self) {
        // c-plane at z0 = 0 (in 3D: depth axis = Re z0)
        self.set_base(Frame4::from_axes([2, 3, 0, 1]));
        self.origin = [0.0, 0.0, -0.6, 0.0];
        self.scale = 1.5;
    }
    fn preset_julia(&mut self, c: [f64; 2]) {
        // z0-plane at fixed c (in 3D: depth axis = Re c)
        self.set_base(Frame4::from_axes([0, 1, 2, 3]));
        self.origin = [0.0, 0.0, c[0], c[1]];
        self.scale = 1.6;
    }

    fn reset_view(&mut self) {
        self.spin = false;
        match self.algebra {
            Algebra::C2 => self.preset_mandelbrot(),
            _ => {
                self.set_base(Frame4::identity());
                self.origin = [0.0; 4];
                self.scale = 1.6;
            }
        }
        self.cam = Camera::default_view();
        if self.dim == Dim::D3 && self.algebra == Algebra::C2 {
            self.origin = [0.0; 4];
            self.cam.target = [-0.6, 0.0, 0.0];
        }
    }

    /// Sensible iteration default: 3D needs far fewer iterations than 2D.
    fn default_iters(&mut self) {
        self.max_iter = match (self.dim, self.algebra) {
            (Dim::D2, Algebra::C2 | Algebra::Quaternion | Algebra::Tessarine) => 200,
            (Dim::D3, Algebra::C2) => 60,
            (_, Algebra::Bulb | Algebra::TessaBulb) => 12,
            (Dim::D3, _) => 24,
        };
    }

    fn zoom(&self) -> f64 {
        1.5 / self.scale
    }

    fn pan(&mut self, ds: f64, dt: f64) {
        let f = self.fr();
        let a1 = f.col(0);
        let a2 = f.col(1);
        for k in 0..4 {
            self.origin[k] += self.scale * (ds * a1[k] + dt * a2[k]);
        }
    }

    fn orbit_cam(&mut self, dyaw: f64, dpitch: f64) {
        self.cam.yaw += dyaw;
        self.cam.pitch = (self.cam.pitch + dpitch).clamp(-1.55, 1.55);
    }

    /// Radius in R^4 that contains the filled set (escape-radius bound), with a margin.
    fn bound_radius(&self) -> f64 {
        let rad = |b: f64, c: f64| 0.5 * (1.0 + b + ((1.0 + b) * (1.0 + b) + 4.0 * c).sqrt());
        let r = match self.algebra {
            Algebra::C2 => 8f64.sqrt(),
            Algebra::Quaternion => rad(norm4(self.bparam), norm4(self.cparam)),
            Algebra::Tessarine => {
                // per idempotent component, then back to original coordinates
                let idem = |p: [f32; 4]| {
                    let p = p.map(|x| x as f64);
                    let a = ((p[0] + p[3]).powi(2) + (p[1] - p[2]).powi(2)).sqrt();
                    let b = ((p[0] - p[3]).powi(2) + (p[1] + p[2]).powi(2)).sqrt();
                    (a, b)
                };
                let (b1, b2) = idem(self.bparam);
                let (c1, c2) = idem(self.cparam);
                let (r1, r2) = (rad(b1, c1), rad(b2, c2));
                ((r1 * r1 + r2 * r2) / 2.0).sqrt()
            }
            Algebra::Bulb | Algebra::TessaBulb => {
                if self.bulb_mandel {
                    2.0
                } else {
                    rad(0.0, norm4(self.cparam))
                }
            }
        };
        r * 1.02
    }

    fn world_at(&self, rect: egui::Rect, pos: egui::Pos2) -> [f64; 4] {
        let (s, t) = screen_st(rect, pos);
        let f = self.fr();
        let a1 = f.col(0);
        let a2 = f.col(1);
        std::array::from_fn(|k| self.origin[k] + self.scale * (s * a1[k] + t * a2[k]))
    }

    // ---------- input ----------
    fn handle_keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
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
                [
                    i.key_pressed(Key::R),
                    i.key_pressed(Key::Space),
                    i.key_pressed(Key::X),
                    i.key_pressed(Key::C),
                    i.key_pressed(Key::F),
                ],
            )
        });
        let [l, r, u, d, zin, zout] = down;
        let h = (r as i32 - l as i32) as f64;
        let v = (u as i32 - d as i32) as f64;
        let hidden = if self.dim == Dim::D3 { 3 } else { 2 };
        if shift {
            self.rot(0, hidden, h * 0.8 * dt);
            self.rot(1, 3, v * 0.8 * dt);
        } else if self.dim == Dim::D2 {
            self.pan(h * 0.8 * dt, v * 0.8 * dt);
        } else {
            self.orbit_cam(-h * 1.5 * dt, v * 1.5 * dt);
        }
        let zf = (1.5 * dt).exp();
        let target = if self.dim == Dim::D2 { &mut self.scale } else { &mut self.cam.dist };
        if zin {
            *target /= zf;
        }
        if zout {
            *target *= zf;
        }
        if down.iter().any(|&b| b) {
            self.interacting = true;
            ctx.request_repaint();
        }
        if pressed[0] {
            self.reset_view();
        }
        if pressed[1] {
            self.spin = !self.spin;
        }
        if self.dim == Dim::D3 && pressed[3] {
            self.center_camera();
        }
        if self.dim == Dim::D3 && pressed[4] {
            self.frame_object();
        }
        if pressed[2] {
            match self.dim {
                Dim::D2 | Dim::D3 => self.swap_view_planes(),
            }
        }
    }

    fn handle_mouse(&mut self, rect: egui::Rect, resp: &egui::Response, ui: &egui::Ui) {
        let mods = ui.input(|i| i.modifiers);
        let h = rect.height() as f64;
        let d = resp.drag_delta();
        let (dx, dy) = (d.x as f64 / h * 2.0, -(d.y as f64) / h * 2.0);

        if resp.dragged() {
            self.interacting = true;
        }

        if resp.dragged_by(egui::PointerButton::Primary) {
            if mods.shift {
                let hidden = if self.dim == Dim::D3 { 3 } else { 2 };
                self.rot(0, hidden, -dx * 1.5);
                self.rot(1, 3, -dy * 1.5);
            } else if mods.ctrl || mods.command {
                if self.dim == Dim::D3 {
                    self.rot(2, 3, -dx * 1.5);
                } else {
                    self.rot(0, 3, -dx * 1.5);
                    self.rot(1, 2, -dy * 1.5);
                }
            } else if self.dim == Dim::D2 {
                self.pan(-dx, -dy);
            } else {
                self.orbit_cam(-dx * 1.5, dy * 1.5);
            }
        }
        if self.dim == Dim::D3 && resp.dragged_by(egui::PointerButton::Secondary) {
            let (_, _, right, up) = self.cam.basis();
            for k in 0..3 {
                self.cam.target[k] -= (right[k] * dx + up[k] * dy) * self.cam.dist * 0.5;
            }
        }

        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
            if scroll != 0.0 {
                self.interacting = true;
                let f = (-scroll * 0.0025).exp();
                match self.dim {
                    Dim::D3 => self.cam.dist *= f,
                    Dim::D2 => {
                        if let Some(pos) = resp.hover_pos() {
                            let before = self.world_at(rect, pos);
                            self.scale *= f;
                            let after = self.world_at(rect, pos);
                            for k in 0..4 {
                                self.origin[k] += before[k] - after[k];
                            }
                        }
                    }
                }
            }
        }

        if self.dim == Dim::D2 && resp.secondary_clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.origin = self.world_at(rect, pos);
                self.bake();
                self.base.swap_planes();
            }
        }
    }

    // ---------- uniforms ----------
    fn uniforms(&self, rect: egui::Rect, size: (u32, u32)) -> Uniforms {
        let (pos, fwd, right, up) = self.cam.basis();
        let f = self.fr();
        let a: [[f64; 4]; 3] = [f.col(0), f.col(1), f.col(2)];
        let bound = match self.bound() {
            Some((c, r)) => f3w(c, r as f32),
            None => [0.0, 0.0, 0.0, -1.0],
        };

        let (o_hi, o_lo) = hyperjulia::uniforms::split_hi_lo(self.origin);
        let integer_power = (self.power - self.power.round()).abs() < 1e-6;
        let hp = self.algebra.is_bulb()
            && integer_power
            && match self.precision {
                0 => false,
                2 => true,
                _ => match self.dim {
                    Dim::D3 => self.cam.dist < 0.02,
                    Dim::D2 => self.scale < 1e-3,
                },
            };
        Uniforms {
            origin: o_hi,
            origin_lo: o_lo,
            fx2: [hp as u32 as f32, 1.0, 0.0, 0.0],
            a1: f4(a[0]),
            a2: f4(a[1]),
            a3: f4(a[2]),
            cparam: self.cparam,
            bparam: if self.algebra == Algebra::C2 || self.algebra.is_bulb() { [0.0; 4] } else { self.bparam },
            view: [rect.width() / rect.height(), self.scale as f32, self.max_iter as f32, self.algebra.id()],
            color: [self.shift, self.density, self.mode as f32, self.edge],
            misc: [
                size.1 as f32,
                if self.dim == Dim::D3 { 3.0 } else { 2.0 },
                self.de_method as f32,
                self.fudge,
            ],
            cam_pos: f3w(pos, self.eps_factor),
            cam_fwd: f3w(fwd, (self.cam.fov_deg.to_radians() * 0.5).tan()),
            cam_right: f3w(right, self.max_steps as f32),
            cam_up: f3w(up, self.level),
            bound,
            misc2: [self.clip_on as u32 as f32, self.clip_axis as f32, self.clip_offset, self.exposure],
            fx: [self.power, self.bulb_mandel as u32 as f32, self.shadows as u32 as f32, self.ao as u32 as f32],
        }
    }

    // ---------- UI ----------
    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("hyperjulia");
        ui.horizontal(|ui| {
            let before = self.dim;
            ui.selectable_value(&mut self.dim, Dim::D2, "2D slice");
            ui.selectable_value(&mut self.dim, Dim::D3, "3D slice");
            if self.dim != before {
                self.spin_speeds = [0.0; 6];
                self.spin_speeds[if self.dim == Dim::D3 { 2 } else { 1 }] = 0.2;
                self.default_iters();
                self.reset_view();
            }
        });
        ui.horizontal(|ui| {
            if ui.button("⟲ Reset view").on_hover_text("R").clicked() {
                self.reset_view();
            }
            let (lbl, tip) = match self.dim {
                Dim::D2 => ("⊥ Orthogonal", "X: swap to the orthogonal plane through the view center"),
                Dim::D3 => ("⇄ Swap depth axis", "X: exchange the 3D depth axis with the hidden axis"),
            };
            if ui.button(lbl).on_hover_text(tip).clicked() {
                self.swap_view_planes();
            }
        });
        match self.dim {
            Dim::D2 => {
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
            }
            Dim::D3 => {
                ui.horizontal(|ui| {
                    ui.label("Distance");
                    if ui.button("−").clicked() {
                        self.cam.dist *= 1.25;
                    }
                    if ui.button("+").clicked() {
                        self.cam.dist *= 0.8;
                    }
                    ui.add(egui::Slider::new(&mut self.cam.dist, 0.001..=20.0).logarithmic(true));
                });
            }
        }

        egui::CollapsingHeader::new("Controls").default_open(false).show(ui, |ui| {
            let rows: &[(&str, &str)] = match self.dim {
                Dim::D2 => &[
                    ("drag / arrows", "pan"),
                    ("scroll / + = PgUp / - PgDn", "zoom"),
                    ("shift-drag / shift+arrows", "tilt into hidden axes"),
                    ("ctrl-drag", "tilt the other way"),
                    ("right-click", "orthogonal plane through point"),
                    ("X", "orthogonal plane through center"),
                    ("Space", "toggle auto-rotate"),
                    ("R", "reset view"),
                ],
                Dim::D3 => &[
                    ("drag / arrows", "orbit camera"),
                    ("right-drag", "pan camera target"),
                    ("scroll / + = PgUp / - PgDn", "dolly in / out"),
                    ("shift-drag / shift+arrows", "tilt view axes into the hidden axis"),
                    ("ctrl-drag", "tilt depth axis into the hidden axis"),
                    ("X", "swap depth axis <-> hidden axis"),
                    ("C / F", "center / frame the object"),
                    ("Space", "toggle auto-rotate (4D)"),
                    ("R", "reset view"),
                ],
            };
            egui::Grid::new("help").striped(true).show(ui, |ui| {
                for (k, v) in rows {
                    ui.monospace(*k);
                    ui.label(*v);
                    ui.end_row();
                }
            });
        });
        ui.separator();

        ui.label("Algebra");
        let before = self.algebra;
        ui.radio_value(&mut self.algebra, Algebra::C2, "C² family  (z₀, c)");
        ui.radio_value(&mut self.algebra, Algebra::Quaternion, "Quaternion  q² + bq + c");
        ui.radio_value(&mut self.algebra, Algebra::Tessarine, "Tessarine  w² + bw + c");
        ui.radio_value(&mut self.algebra, Algebra::Bulb, "Hyperbulb  (4D Mandelbulb, power n)");
        ui.radio_value(&mut self.algebra, Algebra::TessaBulb, "Tessabulb  (tessarine bulb, Hopf power)");
        if self.algebra != before {
            if self.algebra.is_bulb() {
                self.mode = 4;
            }
            self.default_iters();
            self.reset_view();
        }

        let names = self.algebra.axis_names();
        if self.algebra == Algebra::C2 {
            if self.dim == Dim::D2 {
                ui.small("Right-click swaps to the orthogonal plane through the clicked point.");
            }
        } else if self.algebra.is_bulb() {
            ui.add(egui::Slider::new(&mut self.power, 2.0..=16.0).text("power n"));
            ui.horizontal(|ui| {
                ui.radio_value(&mut self.bulb_mandel, true, "Mandelbrot-type (c = p)");
                ui.radio_value(&mut self.bulb_mandel, false, "Julia-type");
            });
            if !self.bulb_mandel {
                for k in 0..4 {
                    ui.add(egui::Slider::new(&mut self.cparam[k], -1.5..=1.5).text(format!("c {}", names[k])));
                }
            }
            if self.algebra == Algebra::Bulb {
                ui.small("w = 0 slice is the classic Mandelbulb; tilt into w to leave it.");
            } else {
                ui.small("Hopf power: multiplies both phases and the mixing angle χ of the tessarine.");
            }
        } else {
            ui.label("c");
            for k in 0..4 {
                ui.add(egui::Slider::new(&mut self.cparam[k], -1.5..=1.5).text(names[k]));
            }
            ui.label("b  (symmetry breaking; 0 = classic)");
            for k in 0..4 {
                ui.add(egui::Slider::new(&mut self.bparam[k], -1.0..=1.0).text(names[k]));
            }
            if ui.small_button("b = 0").clicked() {
                self.bparam = [0.0; 4];
            }
        }

        ui.separator();
        egui::CollapsingHeader::new("Presets").default_open(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Mandelbrot (reset everything)").clicked() {
                    self.preset_mandelbrot_full();
                }
                if ui.button("Mandelbulb").on_hover_text("power-8 Mandelbulb in 3D").clicked() {
                    self.algebra = Algebra::Bulb;
                    self.preset_mandelbulb();
                }
                if ui.button("Tessabulb").on_hover_text("power-8 tessarine bulb in 3D").clicked() {
                    self.algebra = Algebra::TessaBulb;
                    self.preset_mandelbulb();
                }
            });
            if self.algebra == Algebra::C2 {
                ui.horizontal(|ui| {
                    if ui.button("c-plane").on_hover_text("Mandelbrot plane through the current z₀").clicked() {
                        let z0 = [self.origin[0], self.origin[1]];
                        self.preset_mandelbrot();
                        self.origin[0] = z0[0];
                        self.origin[1] = z0[1];
                    }
                    if ui.button("z₀-plane").on_hover_text("Julia plane of the current c").clicked() {
                        let c = [self.origin[2], self.origin[3]];
                        self.preset_julia(c);
                        if self.dim == Dim::D3 {
                            self.frame_object();
                        }
                    }
                });
            }
            ui.label(if self.dim == Dim::D3 { "axis-aligned slices (shown axes):" } else { "coordinate planes:" });
            let names = self.algebra.axis_names();
            ui.horizontal_wrapped(|ui| {
                for drop in (0..4).rev() {
                    let shown: Vec<&str> = (0..4).filter(|&k| k != drop).map(|k| names[k]).collect();
                    let label = if self.dim == Dim::D3 { shown.join(", ") } else { format!("{}, {}", shown[0], shown[1]) };
                    if ui.button(label).clicked() {
                        self.preset_axes(drop);
                    }
                }
            });
        });

        egui::CollapsingHeader::new("Orientation in 4D").default_open(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button("zero angles").clicked() {
                    self.angles = [0.0; 6];
                }
                if ui.small_button("bake").on_hover_text("make the current orientation the new zero").clicked() {
                    self.bake();
                }
            });
            let pi = std::f64::consts::PI;
            for k in 0..6 {
                ui.add(
                    egui::Slider::new(&mut self.angles[k], -pi..=pi)
                        .text(plane_label(self.dim, k))
                        .custom_formatter(|v, _| format!("{:+.0}°", v.to_degrees())),
                );
            }
        });

        if self.dim == Dim::D3 {
            egui::CollapsingHeader::new("Camera").default_open(true).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.button("⌖ Center").on_hover_text("C: aim at the center of the object").clicked() {
                        self.center_camera();
                    }
                    if ui.button("⛶ Frame").on_hover_text("F: center and fit the object in view").clicked() {
                        self.frame_object();
                    }
                });
                let pi = std::f64::consts::PI;
                ui.add(egui::Slider::new(&mut self.cam.yaw, -pi..=pi).text("yaw").custom_formatter(|v, _| format!("{:+.0}°", v.to_degrees())));
                ui.add(egui::Slider::new(&mut self.cam.pitch, -1.55..=1.55).text("pitch").custom_formatter(|v, _| format!("{:+.0}°", v.to_degrees())));
                ui.add(egui::Slider::new(&mut self.cam.dist, 0.001..=20.0).logarithmic(true).text("distance"));
                ui.horizontal(|ui| {
                    ui.label("target");
                    for k in 0..3 {
                        ui.add(egui::DragValue::new(&mut self.cam.target[k]).speed(0.01).prefix(["x ", "y ", "d "][k]));
                    }
                });
                ui.add(egui::Slider::new(&mut self.cam.fov_deg, 10.0..=100.0).text("field of view°"));
                ui.add_enabled_ui(self.algebra.is_bulb(), |ui| {
                    if ui
                        .button("💾 Save view for flythrough")
                        .on_hover_text("writes view.txt; the flythrough starts here, looking at the center of the screen")
                        .clicked()
                    {
                        self.save_view();
                    }
                });
                if !self.status.is_empty() {
                    ui.small(&self.status);
                }
            });
        }

        ui.separator();
        egui::CollapsingHeader::new("Slice").default_open(false).show(ui, |ui| {
            ui.label("origin");
            let speed = if self.dim == Dim::D2 { self.scale * 0.01 } else { 0.01 };
            for k in 0..4 {
                ui.add(egui::DragValue::new(&mut self.origin[k]).speed(speed).prefix(format!("{}: ", names[k])));
            }
            let ncols = if self.dim == Dim::D3 { 3 } else { 2 };
            let f = self.fr();
            egui::Grid::new("frame").striped(true).show(ui, |ui| {
                ui.label("");
                for j in 0..ncols {
                    ui.label(["a₁ (x)", "a₂ (y)", "a₃ (depth)"][j]);
                }
                ui.end_row();
                for k in 0..4 {
                    ui.label(names[k]);
                    for j in 0..ncols {
                        ui.monospace(format!("{:+.3}", f.col(j)[k]));
                    }
                    ui.end_row();
                }
            });
        });

        if self.dim == Dim::D3 {
            ui.separator();
            egui::CollapsingHeader::new("3D renderer").default_open(true).show(ui, |ui| {
                ui.label("Distance estimate");
                ui.radio_value(&mut self.de_method, 0, "classic (scalar running derivative)");
                ui.radio_value(&mut self.de_method, 1, "directional (max |∂z/∂xₖ|)");
                ui.radio_value(&mut self.de_method, 2, "gradient (Jacobian, G/|∇G|)");
                ui.add(egui::Slider::new(&mut self.fudge, 0.05..=2.0).text("fudge (step multiplier)"));
                ui.add(egui::Slider::new(&mut self.eps_factor, 0.1..=10.0).logarithmic(true).text("surface ε (× pixel)"));
                ui.add(egui::Slider::new(&mut self.max_steps, 16..=2000).logarithmic(true).text("max steps"));
                ui.add_enabled(
                    self.de_method == 2,
                    egui::Slider::new(&mut self.level, 0.0..=0.1)
                        .logarithmic(true)
                        .smallest_positive(1e-6)
                        .text("level set λ (G = λ)"),
                );
                ui.add(egui::Slider::new(&mut self.exposure, 0.3..=4.0).logarithmic(true).text("exposure"));
                ui.add_enabled_ui(self.algebra.is_bulb(), |ui| {
                    ui.horizontal(|ui| {
                        ui.label("precision");
                        ui.selectable_value(&mut self.precision, 0, "single");
                        ui.selectable_value(&mut self.precision, 1, "auto");
                        ui.selectable_value(&mut self.precision, 2, "double")
                            .on_hover_text("double-float bulb iteration: keeps texture deep down, ~5-10x slower; integer powers only");
                    });
                });
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.shadows, "soft shadows");
                    ui.checkbox(&mut self.ao, "ambient occlusion");
                });
                if self.algebra.is_bulb() {
                    ui.small("Bulbs always use the classic DE (not an algebra).");
                }
                ui.small("Tip: color mode “steps” shows where rays struggle.");
                ui.separator();
                ui.checkbox(&mut self.clip_on, "Cutaway");
                ui.add_enabled_ui(self.clip_on, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("remove");
                        ui.selectable_value(&mut self.clip_axis, 0, "x >");
                        ui.selectable_value(&mut self.clip_axis, 1, "y >");
                        ui.selectable_value(&mut self.clip_axis, 2, "depth >");
                    });
                    ui.add(egui::Slider::new(&mut self.clip_offset, -3.0..=3.0).text("offset"));
                });
            });
        }

        ui.separator();
        egui::CollapsingHeader::new("Auto-rotate").default_open(true).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.spin, "running  (Space)");
                if ui.small_button("all 0").clicked() {
                    self.spin_speeds = [0.0; 6];
                    self.turntable = 0.0;
                }
            });
            ui.small("speed per plane (rad/s); planes combine");
            for k in 0..6 {
                ui.add(egui::Slider::new(&mut self.spin_speeds[k], -1.0..=1.0).text(plane_label(self.dim, k)));
            }
            if self.dim == Dim::D3 {
                ui.add(egui::Slider::new(&mut self.turntable, -1.0..=1.0).text("camera turntable"));
            }
            ui.add(egui::Slider::new(&mut self.breathe_amp, 0.0..=1.0).text("breathing (× view size)"))
                .on_hover_text("slide the slice back and forth along the hidden axis; scales with zoom");
            ui.add(egui::Slider::new(&mut self.breathe_period, 1.0..=30.0).text("breathing period s"));
        });

        egui::CollapsingHeader::new("Iteration & color").default_open(true).show(ui, |ui| {
            ui.add(egui::Slider::new(&mut self.max_iter, 10..=5000).logarithmic(true).text("max iter"));
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.mode, 0, "smooth");
                ui.selectable_value(&mut self.mode, 1, "DE / plain");
                ui.selectable_value(&mut self.mode, 2, "both");
                ui.selectable_value(&mut self.mode, 4, "orbit trap");
                if self.dim == Dim::D3 {
                    ui.selectable_value(&mut self.mode, 3, "steps");
                }
            });
            ui.add(egui::Slider::new(&mut self.density, 0.001..=0.5).logarithmic(true).text("color density"));
            ui.add(egui::Slider::new(&mut self.shift, 0.0..=1.0).text("color shift"));
            if self.dim == Dim::D2 {
                ui.add(egui::Slider::new(&mut self.edge, 0.05..=5.0).logarithmic(true).text("edge sharpness"));
            }
        });

        egui::CollapsingHeader::new("Performance").default_open(false).show(ui, |ui| {
            ui.add(egui::Slider::new(&mut self.render_scale, 0.25..=2.0).text("render scale"));
            ui.add(egui::Slider::new(&mut self.interactive_scale, 0.1..=1.0).text("scale while moving"));
        });

        ui.separator();
        ui.small("f32 precision: detail breaks down past ~1e-5 (deep zoom comes later).");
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
        self.interacting = false;

        egui::Panel::left("controls").resizable(true).default_size(300.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
        });

        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
            let rect = ui.available_rect_before_wrap();
            let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            self.handle_mouse(rect, &resp, ui);
            self.handle_keys(&ctx);

            if self.spin {
                let dt = ctx.input(|i| i.stable_dt).min(0.1) as f64;
                for k in 0..6 {
                    self.angles[k] = wrap_angle(self.angles[k] + self.spin_speeds[k] as f64 * dt);
                }
                if self.dim == Dim::D3 {
                    self.cam.yaw = wrap_angle(self.cam.yaw + self.turntable as f64 * dt);
                }
                // breathing: slide the slice along the hidden axis, amplitude ∝ view scale
                if self.breathe_amp > 0.0 {
                    let old = self.breathe_phase;
                    self.breathe_phase = (old + dt * std::f64::consts::TAU / self.breathe_period.max(0.5) as f64)
                        % std::f64::consts::TAU;
                    let (hidden, len) = match self.dim {
                        Dim::D2 => (2, self.scale),
                        Dim::D3 => (3, self.cam.dist),
                    };
                    let d = self.breathe_amp as f64 * len * (self.breathe_phase.sin() - old.sin());
                    let h = self.fr().col(hidden);
                    for k in 0..4 {
                        self.origin[k] += d * h[k];
                    }
                }
                self.interacting = true;
                ctx.request_repaint();
            }

            let ppp = ctx.pixels_per_point();
            let rs = if self.interacting { self.interactive_scale.min(self.render_scale) } else { self.render_scale };
            let size = (
                ((rect.width() * ppp * rs) as u32).clamp(1, 8192),
                ((rect.height() * ppp * rs) as u32).clamp(1, 8192),
            );
            let u = self.uniforms(rect, size);
            ui.painter()
                .add(eframe::egui_wgpu::Callback::new_paint_callback(rect, FractalCallback { uniforms: u, size }));

            let hud = |pos: egui::Pos2, align: egui::Align2, txt: String| {
                ui.painter().text(pos, align, txt, egui::FontId::monospace(12.0), egui::Color32::from_white_alpha(210));
            };
            match self.dim {
                Dim::D2 => {
                    hud(rect.right_bottom() + egui::vec2(-8.0, -8.0), egui::Align2::RIGHT_BOTTOM, format!("zoom {:.3e}×", self.zoom()));
                    if let Some(pos) = resp.hover_pos() {
                        let w = self.world_at(rect, pos);
                        let names = self.algebra.axis_names();
                        let txt = (0..4).map(|k| format!("{} {:+.6}", names[k], w[k])).collect::<Vec<_>>().join("   ");
                        hud(rect.left_bottom() + egui::vec2(8.0, -8.0), egui::Align2::LEFT_BOTTOM, txt);
                    }
                }
                Dim::D3 => {
                    let method = ["classic", "directional", "gradient"][self.de_method as usize];
                    hud(
                        rect.right_bottom() + egui::vec2(-8.0, -8.0),
                        egui::Align2::RIGHT_BOTTOM,
                        format!("dist {:.3e}   DE {method}   fudge {:.2}   {}×{}", self.cam.dist, self.fudge, size.0, size.1),
                    );
                }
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
