//! Automated zooming flythrough of a hyperbulb slice, rendered headless and piped to ffmpeg.
//!
//! Design:
//!   * Pivoted motion. The slice origin is always the focus point on the surface, so 4D slice
//!     rotations and camera drift pivot about what you are looking at. Nearby structure then moves
//!     by ~ D·dθ (D = camera distance), i.e. the apparent motion is the same at every zoom depth.
//!   * Detail seeking. Every few frames a cone of probe rays is cast; each surface hit is scored by
//!     local roughness (spread of normals around it), openness (room to approach) and viewing
//!     angle. The gaze eases toward the best hit through two cascaded smoothing filters.
//!   * Clearance. The camera dollies in along its line of sight on a log-uniform schedule, but only
//!     while the distance estimate at the new position stays above a fraction of the view distance;
//!     otherwise it holds and turns toward open space.
//!   * Iterations grow with zoom depth so detail keeps resolving.
//!
//! usage: cargo run --release --bin flythrough -- [options]   (see --help)

use hyperjulia::cpu::*;
use hyperjulia::headless::Renderer;
use hyperjulia::slice::Frame4;
use hyperjulia::uniforms::Uniforms;
use std::f64::consts::{PI, TAU};
use std::io::Write;

const HELP: &str = "\
flythrough — automated zooming flythrough of a hyperbulb slice

options (defaults in brackets):
  --out FILE          output video [flythrough.mp4]
  --size WxH          frame size [1280x720]
  --fps N             frames per second [30]
  --tour NAME         flight script: classic | tips  [classic]
                        classic: establish, approach, surface flight, dive
                        tips:    establish, find the outermost tip and approach it, circle it while
                                 spiralling in, seek the highest-contrast branching structure,
                                 dive into holes, skim the surface
  --phases A,B,...    seconds per phase. classic (4): [15,15,20,40], with --view [0,0,10,40]
                      tips (6): [6,8,14,10,14,10]
  --circle R          circling speed around the tip, rad/s (tips tour) [0.35]
  --decades Z         zoom depth during the dive, in powers of 10 [3]
  --orbit R           orbit speed in the establish/approach phases, rad/s [0.15]
  --speed R           forward glide speed, × altitude per second [0.8]
  --turn R            how much the glide heading wanders, rad/s [0.25]
  --look-down DEG     camera pitch below the glide direction [45]
  --altitude K        surface-flight altitude as a fraction of the object radius [0.06]
  --cavity W          preference for flying into holes and tubes during the dive [0.6]
  --breathe-far A     breathing amplitude cap while far away (object units) [0.02]
  --tilt R            peak 4D slice rotation rate into w, rad/s [0.02]
  --drift R           peak camera orbit drift about the focus, rad/s [0.08]
  --steer R           how fast the gaze follows detail, 1/s [0.5]
  --clearance K       min (distance to nearest wall) / (view distance) [0.3]
  --breathe A         breathing: slide the slice along the hidden axis by A × view distance [0.08]
  --breathe-period S  breathing period in seconds [20]
  --no-breathe        turn breathing off
  --still             no breathing and no 4D slice tilt: the slice stays fixed for the whole flight
  --slice a,b,c       start with the slice rotated into the hidden axis, radians, in the planes
                      x–w, y–w, depth–w (an intermediate slice; e.g. 0,0,0.6) [0,0,0]
  --color-cycle R     slowly cycle the palette, cycles per second (e.g. 0.01) [0]
  --exposure E        brightness multiplier [1.6]
  --precision P       auto | single | double. double = double-float (~48-bit) bulb iteration on the GPU,
                      ~5-10x slower but keeps texture far below the f32 floor (~1e-4). auto switches
                      to double below altitude 3e-3 [auto]
  --fudge F           ray step multiplier; lower = fewer artifacts, slower [0.9; tessabulb 0.7]
  --tessa             use the tessarine bulb instead of the hyperbulb
  --power N           bulb power [8]
  --julia a,b,c,d     Julia-type hyperbulb with this c (default: Mandelbrot-type)
  --view FILE         start from a view saved in the app (\"Save view for flythrough\")
  --seed N            random seed for the start direction and motion [1]
  --ss N              supersampling factor [1]
  --iters N           base iterations [12]
  --iters-per-decade N  extra iterations per decade of zoom [3]
  --render-iters N    extra iterations for rendering only (the camera path is unchanged) [0]
  --shadows 0|1  --ao 0|1   lighting toggles [1, 1]
  --density X  --shift X     orbit-trap colouring [0.03, 0.0]
  --gpu-budget MS     target GPU time per submitted tile; smaller keeps the desktop responsive [40]
  --gpu-duty F        fraction of GPU time the renderer may use; it pauses between tiles so the
                      desktop can draw (integrated GPUs freeze otherwise) [0.8]
  --frames DIR        write PPM frames to DIR instead of piping to ffmpeg
";

struct Args {
    out: String,
    w: u32,
    h: u32,
    fps: f64,
    phases: Option<Vec<f64>>,
    tour: String,
    circle: f64,
    decades: f64,
    orbit: f64,
    strafe: f64,
    turn: f64,
    look_down: f64,
    altitude: f64,
    cavity: f64,
    breathe_far: f64,
    tilt: f64,
    drift: f64,
    steer: f64,
    clearance: f64,
    power: f64,
    breathe: f64,
    breathe_period: f64,
    slice: [f64; 3],
    color_cycle: f64,
    exposure: f64,
    fudge: Option<f64>,
    precision: String,
    tessa: bool,
    julia: Option<V4>,
    view: Option<String>,
    seed: u64,
    ss: u32,
    iters: f64,
    iters_per_decade: f64,
    render_iters: f64,
    shadows: bool,
    ao: bool,
    density: f32,
    shift: f32,
    frames: Option<String>,
    gpu_budget: f64,
    gpu_duty: f64,
}

fn parse_args() -> Args {
    let mut a = Args {
        out: "flythrough.mp4".into(),
        w: 1280,
        h: 720,
        fps: 30.0,
        phases: None,
        tour: "classic".into(),
        circle: 0.35,
        decades: 3.0,
        orbit: 0.15,
        strafe: 0.8,
        turn: 0.25,
        look_down: 45.0,
        altitude: 0.06,
        cavity: 0.6,
        breathe_far: 0.02,
        tilt: 0.02,
        drift: 0.08,
        steer: 0.5,
        clearance: 0.3,
        power: 8.0,
        breathe: 0.08,
        breathe_period: 20.0,
        slice: [0.0; 3],
        color_cycle: 0.0,
        exposure: 1.6,
        fudge: None,
        precision: "auto".into(),
        tessa: false,
        julia: None,
        view: None,
        seed: 1,
        ss: 1,
        iters: 12.0,
        iters_per_decade: 3.0,
        render_iters: 0.0,
        shadows: true,
        ao: true,
        density: 0.03,
        shift: 0.0,
        frames: None,
        gpu_budget: 40.0,
        gpu_duty: 0.8,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let num = |s: &str| -> f64 { s.parse().unwrap_or_else(|_| panic!("bad number: {s}")) };
    while i < args.len() {
        let k = args[i].as_str();
        if k == "--help" || k == "-h" {
            print!("{HELP}");
            std::process::exit(0);
        }
        if k == "--tessa" || k == "--no-breathe" || k == "--still" {
            match k {
                "--tessa" => a.tessa = true,
                "--no-breathe" => a.breathe = 0.0,
                _ => {
                    a.breathe = 0.0;
                    a.tilt = 0.0;
                }
            }
            i += 1;
            continue;
        }
        let v = args.get(i + 1).cloned().unwrap_or_else(|| panic!("missing value for {k}"));
        match k {
            "--out" => a.out = v,
            "--size" => {
                let (w, h) = v.split_once('x').expect("--size WxH");
                a.w = w.parse().unwrap();
                a.h = h.parse().unwrap();
            }
            "--fps" => a.fps = num(&v),
            "--phases" => a.phases = Some(v.split(',').map(num).collect()),
            "--tour" => a.tour = v,
            "--circle" => a.circle = num(&v),
            "--seconds" => panic!("--seconds was replaced by --phases A,B,C,D"),
            "--orbit" => a.orbit = num(&v),
            "--speed" => a.strafe = num(&v),
            "--turn" => a.turn = num(&v),
            "--look-down" => a.look_down = num(&v),
            "--altitude" => a.altitude = num(&v),
            "--cavity" => a.cavity = num(&v),
            "--breathe-far" => a.breathe_far = num(&v),
            "--decades" => a.decades = num(&v),
            "--tilt" => a.tilt = num(&v),
            "--drift" => a.drift = num(&v),
            "--steer" => a.steer = num(&v),
            "--clearance" => a.clearance = num(&v),
            "--power" => a.power = num(&v),
            "--breathe" => a.breathe = num(&v),
            "--breathe-period" => a.breathe_period = num(&v),
            "--slice" => {
                let p: Vec<f64> = v.split(',').map(num).collect();
                assert!(p.len() == 3, "--slice needs 3 angles");
                a.slice = [p[0], p[1], p[2]];
            }
            "--color-cycle" => a.color_cycle = num(&v),
            "--exposure" => a.exposure = num(&v),
            "--fudge" => a.fudge = Some(num(&v)),
            "--precision" => a.precision = v,
            "--julia" => {
                let c: Vec<f64> = v.split(',').map(num).collect();
                a.julia = Some([c[0], c[1], c[2], c[3]]);
            }
            "--view" => a.view = Some(v),
            "--seed" => a.seed = num(&v) as u64,
            "--ss" => a.ss = num(&v) as u32,
            "--iters" => a.iters = num(&v),
            "--iters-per-decade" => a.iters_per_decade = num(&v),
            "--render-iters" => a.render_iters = num(&v),
            "--shadows" => a.shadows = num(&v) != 0.0,
            "--ao" => a.ao = num(&v) != 0.0,
            "--density" => a.density = num(&v) as f32,
            "--shift" => a.shift = num(&v) as f32,
            "--frames" => a.frames = Some(v),
            "--gpu-budget" => a.gpu_budget = num(&v),
            "--gpu-duty" => a.gpu_duty = num(&v),
            _ => panic!("unknown option {k} (try --help)"),
        }
        i += 2;
    }
    a
}

// ---------------- small utilities ----------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Smooth pseudo-random signal in [-1, 1]: two incommensurate slow sines.
struct Wobble {
    f: [f64; 2],
    ph: [f64; 2],
}
impl Wobble {
    fn new(r: &mut Rng) -> Self {
        Self { f: [0.03 + 0.05 * r.next(), 0.07 + 0.06 * r.next()], ph: [TAU * r.next(), TAU * r.next()] }
    }
    fn at(&self, t: f64) -> f64 {
        0.65 * (TAU * self.f[0] * t + self.ph[0]).sin() + 0.35 * (TAU * self.f[1] * t + self.ph[1]).sin()
    }
}

fn basis(n: V3) -> (V3, V3) {
    let a = if n[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let t1 = unit3(cross3(n, a));
    (t1, cross3(n, t1))
}

/// Rotate vector x about unit axis k by angle a (Rodrigues).
fn rot3(x: V3, k: V3, a: f64) -> V3 {
    let (s, c) = a.sin_cos();
    let kx = cross3(k, x);
    let kd = dot3(k, x) * (1.0 - c);
    [x[0] * c + kx[0] * s + k[0] * kd, x[1] * c + kx[1] * s + k[1] * kd, x[2] * c + kx[2] * s + k[2] * kd]
}

// ---------------- planner ----------------

struct Planner {
    bulb: Bulb,
    frame: Frame4,
    q: V4,  // focus point in R^4 = slice origin = rotation pivot
    v: V3,  // camera position relative to q (slice coords)
    l: V3,  // look direction (smoothed)
    lt: V3, // intermediate smoothed target direction
    dstar: V3,
    up: V3,
    rng: Rng,
}

impl Planner {
    fn to4(&self, x: V3) -> V4 {
        let mut p = self.q;
        for k in 0..3 {
            let c = self.frame.col(k);
            for i in 0..4 {
                p[i] += x[k] * c[i];
            }
        }
        p
    }
    fn de3(&self, x: V3) -> f64 {
        self.bulb.de(self.to4(x))
    }
    fn normal(&self, x: V3, h: f64) -> V3 {
        let k = [[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]];
        let mut n = [0.0; 3];
        for kk in k {
            let d = self.de3(add3(x, mul3(kk, h)));
            n = add3(n, mul3(kk, d));
        }
        unit3(n)
    }
    /// Sphere-trace from ro along rd; distance to the surface or None.
    fn march(&self, ro: V3, rd: V3, tmax: f64, eps_rel: f64) -> Option<f64> {
        let mut t = 0.0;
        for _ in 0..600 {
            let d = self.de3(add3(ro, mul3(rd, t)));
            if d < eps_rel * t.max(tmax * 1e-3) {
                return Some(t);
            }
            t += d * 0.9;
            if t > tmax {
                return None;
            }
        }
        Some(t)
    }

    /// Detail score of the surface hit along `dir` from the camera.
    fn score(&self, dir: V3, s: f64, cavity: f64) -> Option<f64> {
        let cam = self.v;
        let t = self.march(cam, dir, 6.0 * s, 2e-3)?;
        let hit = add3(cam, mul3(dir, t));
        let e = 0.004 * t;
        let n = self.normal(hit, e);
        let facing = dot3(mul3(dir, -1.0), n);
        if facing < 0.15 {
            return Some(-1.0);
        }
        let (t1, t2) = basis(n);
        let rho = 0.22 * t;
        let mut rough = 0.0;
        for k in 0..6 {
            let a = k as f64 * PI / 3.0;
            let off = add3(mul3(t1, a.cos() * rho), mul3(t2, a.sin() * rho));
            let start = add3(add3(hit, off), mul3(n, 0.6 * rho));
            match self.march(start, mul3(n, -1.0), 2.0 * rho, 2e-3) {
                Some(tt) => {
                    let hp = add3(start, mul3(n, -tt));
                    rough += 1.0 - dot3(n, self.normal(hp, e)).clamp(-1.0, 1.0);
                }
                None => rough += 1.0, // a gap or overhang: count as detail
            }
        }
        rough /= 6.0;
        let open = (self.de3(add3(hit, mul3(n, 0.5 * t))) / (0.5 * t)).clamp(0.0, 1.0);
        let center = dot3(dir, self.l);
        // cavity preference: surfaces farther away than the current focus are holes / tube mouths
        let deep = (t / s).ln().clamp(0.0, 2.0);
        Some(rough * (0.25 + open) * facing.sqrt() + 0.12 * center + cavity * deep * open)
    }

    fn retarget(&mut self, s: f64, cavity: f64) {
        let (t1, t2) = basis(self.l);
        let mut best = (f64::MIN, unit3(sub3(self.center3(), self.v)));
        for k in 0..28 {
            let (alpha, beta) = if k == 0 {
                (0.0, 0.0)
            } else {
                (0.5 * self.rng.next().sqrt(), TAU * self.rng.next())
            };
            let dir = unit3(add3(
                mul3(self.l, alpha.cos()),
                mul3(add3(mul3(t1, beta.cos()), mul3(t2, beta.sin())), alpha.sin()),
            ));
            if let Some(sc) = self.score(dir, s, cavity) {
                if sc > best.0 {
                    best = (sc, dir);
                }
            }
        }
        self.dstar = best.1;
    }

    /// Re-pivot: make the surface point along the look direction the new slice origin.
    fn repivot(&mut self, s_guess: f64) -> Option<f64> {
        let s = self.march(self.v, self.l, 8.0 * s_guess, 1e-3)?;
        let f3 = add3(self.v, mul3(self.l, s));
        self.q = self.to4(f3);
        self.v = mul3(self.l, -s);
        Some(s)
    }

    /// Center of the object (the 4D origin's projection) in slice coords relative to the pivot.
    fn center3(&self) -> V3 {
        std::array::from_fn(|k| -dot4(self.q, self.frame.col(k)))
    }

    fn rotate_camera(&mut self, axis: V3, a: f64) {
        self.v = rot3(self.v, axis, a);
        self.l = rot3(self.l, axis, a);
        self.lt = rot3(self.lt, axis, a);
        self.dstar = rot3(self.dstar, axis, a);
        self.up = rot3(self.up, axis, a);
    }
}

fn read_view(path: &str) -> std::collections::HashMap<String, Vec<f64>> {
    let txt = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    txt.lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let k = it.next()?.to_string();
            Some((k, it.map(|x| x.parse().unwrap()).collect()))
        })
        .collect()
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    if e1 <= e0 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn main() {
    let a = parse_args();
    let mut rng = Rng(0x9E3779B97F4A7C15 ^ a.seed.wrapping_mul(0x2545F4914F6CDD1D));
    for _ in 0..4 {
        rng.next();
    }

    let kind = if a.tessa { BulbKind::Tessa } else { BulbKind::Hyper };
    let mut bulb = Bulb { kind, power: a.power, mandel: a.julia.is_none(), c: a.julia.unwrap_or([0.0; 4]), max_iter: a.iters as u32 };
    let mut frame = Frame4::identity();
    let mut q = [0.0; 4];
    let v: V3;
    let from_view = a.view.is_some();
    if let Some(path) = &a.view {
        let m = read_view(path);
        bulb.kind = match m.get("algebra").map(|x| x[0] as i32) {
            Some(3) => BulbKind::Hyper,
            Some(4) => BulbKind::Tessa,
            _ => panic!("the flythrough supports hyperbulb and tessabulb views only"),
        };
        bulb.power = m["power"][0];
        bulb.mandel = m["mandel"][0] != 0.0;
        let c = &m["c"];
        bulb.c = [c[0], c[1], c[2], c[3]];
        let f = &m["frame"];
        frame = Frame4::from_cols(std::array::from_fn(|j| std::array::from_fn(|i| f[4 * j + i])));
        let o = &m["origin"];
        let ct = &m["camtarget"];
        let cp = &m["campos"];
        q = [o[0], o[1], o[2], o[3]];
        for k in 0..3 {
            for i in 0..4 {
                q[i] += ct[k] * frame.col(k)[i];
            }
        }
        v = [cp[0] - ct[0], cp[1] - ct[1], cp[2] - ct[2]];
    } else {
        let yaw = TAU * rng.next();
        let pitch = 0.15 + 0.35 * rng.next();
        v = [pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()];
    }
    if !from_view {
        for (k, &(i, j)) in [(0usize, 3usize), (1, 3), (2, 3)].iter().enumerate() {
            if a.slice[k] != 0.0 {
                frame.rotate(i, j, a.slice[k]);
            }
        }
    }
    let tips = match a.tour.as_str() {
        "classic" => false,
        "tips" => true,
        other => panic!("unknown --tour {other} (classic | tips)"),
    };
    let default_ph: Vec<f64> = if tips {
        vec![6.0, 8.0, 14.0, 10.0, 14.0, 10.0]
    } else if from_view {
        vec![0.0, 0.0, 10.0, 40.0]
    } else {
        vec![15.0, 15.0, 20.0, 40.0]
    };
    let ph = a.phases.clone().unwrap_or(default_ph);
    assert_eq!(ph.len(), if tips { 6 } else { 4 }, "--phases needs {} numbers for this tour", if tips { 6 } else { 4 });
    // boundaries: cumulative phase ends
    let bnd: Vec<f64> = ph.iter().scan(0.0, |acc, x| { *acc += x; Some(*acc) }).collect();
    let total = *bnd.last().unwrap();
    // classic boundaries (for tips, the centre-orbit approach is never used)
    let (t_ab, t_bc, t_cd) = if tips {
        (f64::INFINITY, f64::INFINITY, f64::INFINITY)
    } else {
        (bnd[0], bnd[1], bnd[2])
    };

    let l = unit3(mul3(v, -1.0));
    let mut pl = Planner {
        bulb,
        frame,
        q,
        v,
        l,
        lt: l,
        dstar: l,
        up: unit3(sub3([0.0, 1.0, 0.0], mul3(l, l[1]))),
        rng,
    };
    let r4 = if pl.bulb.mandel { 2.0 } else { 0.5 * (1.0 + (1.0 + 4.0 * norm4(pl.bulb.c)).sqrt()) } * 1.02;

    // object radius about the slice origin (probe from outside along many directions)
    let mut r_obj: f64 = 0.0;
    for k in 0..64 {
        let z = 1.0 - 2.0 * (k as f64 + 0.5) / 64.0;
        let ang = k as f64 * 2.399963;
        let d = [(1.0 - z * z).sqrt() * ang.cos(), z, (1.0 - z * z).sqrt() * ang.sin()];
        if let Some(t) = pl.march(mul3(d, r4), mul3(d, -1.0), r4, 1e-4) {
            r_obj = r_obj.max(r4 - t);
        }
    }
    let r_obj = r_obj.max(0.3);
    let half_fov = 25f64.to_radians();
    let s_far = 1.25 * r_obj / half_fov.tan();
    let s_near = 1.6 * a.altitude * r_obj; // end of the approach (surface distance straight ahead)

    // start: center mode (orbit about the object center) unless starting from a saved view
    let mut surface_mode = from_view || (!tips && t_bc <= 0.0);
    if !surface_mode {
        pl.v = mul3(unit3(v), s_far);
        pl.l = unit3(mul3(pl.v, -1.0));
        pl.lt = pl.l;
        pl.dstar = pl.l;
    }
    let mut s = if surface_mode {
        pl.repivot(norm3(pl.v)).expect("the starting view does not look at the surface")
    } else {
        pl.march(pl.v, pl.l, 2.0 * s_far, 1e-3).unwrap_or(s_far - r_obj)
    };
    let mut approach_t0: Option<f64> = None; // surface distance at the start of the approach
    let alt_near = a.altitude * r_obj;
    let mut s_dive0 = alt_near;
    let mut dive_started = false;
    let mut glide_init = false;
    let mut glide_alt0 = alt_near;
    let mut alt_target = alt_near;
    let mut heading: V3 = [1.0, 0.0, 0.0];
    let mut n_smooth: V3 = [0.0, 1.0, 0.0];
    // tips tour state
    let mut tip_init = false;
    let (mut tip_axis, mut tip_e1, mut tip_e2): (V3, V3, V3) = ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let (mut tip_phi, mut tip_eps, mut tip_d0) = (0.0f64, 0.5f64, 1.0f64);
    let mut seek_alt0 = 0.0f64;
    let mut skim_alt: Option<f64> = None;
    let mut dive_alt0: Option<f64> = None;
    let mut s_alt = alt_near;
    let mut breathe_phase = 0.0f64;

    let wob: Vec<Wobble> = (0..8).map(|_| Wobble::new(&mut pl.rng)).collect();

    let (rw, rh) = (a.w * a.ss, a.h * a.ss);
    let renderer = Renderer::new(rw, rh);
    eprintln!("GPU: {}   render {}x{} -> {}x{}", renderer.adapter_name, rw, rh, a.w, a.h);
    if tips {
        eprintln!(
            "object radius {:.3}, tips tour: establish {}s, find tip {}s, circle {}s, seek {}s, dive {}s ({} decades), skim {}s",
            r_obj, ph[0], ph[1], ph[2], ph[3], ph[4], a.decades, ph[5]
        );
    } else {
        eprintln!(
            "object radius {:.3}, phases: establish {}s, approach {}s, surface {}s, dive {}s ({} decades)",
            r_obj, ph[0], ph[1], ph[2], ph[3], a.decades
        );
    }

    let nframes = (total * a.fps).round() as usize;
    let dt = 1.0 / a.fps;
    let dive_len = if tips { ph[4] } else { ph[3] };
    let zr = a.decades * std::f64::consts::LN_10 / dive_len.max(1e-3);
    let retarget_every = ((a.fps / 5.0).round() as usize).max(1);

    let mut ff = None;
    if a.frames.is_none() {
        let child = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
            .arg(format!("{}x{}", a.w, a.h))
            .args(["-r", &a.fps.to_string(), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p"])
            .arg(&a.out)
            .stdin(std::process::Stdio::piped())
            .spawn();
        match child {
            Ok(c) => ff = Some(c),
            Err(e) => panic!("could not start ffmpeg ({e}); install it (sudo apt install ffmpeg) or use --frames DIR"),
        }
    } else {
        std::fs::create_dir_all(a.frames.as_ref().unwrap()).unwrap();
    }

    let t_start = std::time::Instant::now();
    for fi in 0..nframes {
        let t = fi as f64 * dt;
        // phase weights, blended over a few seconds around each boundary
        let w_orbit = 1.0 - smoothstep(t_bc - 3.0, t_bc + 1.0, t); // establish + approach
        let w_surf = smoothstep(t_bc - 1.0, t_bc + 3.0, t) * (1.0 - smoothstep(t_cd - 2.0, t_cd + 6.0, t));
        let w_dive = smoothstep(t_cd - 2.0, t_cd + 6.0, t);
        let phase_name = if tips {
            ["establish", "find tip", "circle", "seek", "dive", "skim"][bnd.iter().position(|&b| t < b).unwrap_or(5)]
        } else if t < t_ab {
            "establish"
        } else if t < t_bc {
            "approach"
        } else if t < t_cd {
            "surface"
        } else {
            "dive"
        };

        // 1. subtle 4D slice rotation about the current pivot (planes x-w, y-w, depth-w)
        for (k, &(i, j)) in [(0usize, 3usize), (1, 3), (2, 3)].iter().enumerate() {
            pl.frame.rotate(i, j, a.tilt * wob[k].at(t) * dt);
        }
        pl.frame.reorthonormalize();

        // 1b. breathing along the hidden axis; amplitude ∝ view distance, capped while far away
        if a.breathe > 0.0 {
            let amp = (a.breathe * s).min(a.breathe_far);
            let old = breathe_phase;
            breathe_phase += dt * TAU / a.breathe_period.max(0.5);
            let d = amp * (breathe_phase.sin() - old.sin());
            let h = pl.frame.col(3);
            for i in 0..4 {
                pl.q[i] += d * h[i];
            }
        }

        let right = unit3(cross3(pl.l, pl.up));
        let up = pl.up;

        if tips && !surface_mode && t >= bnd[0] {
            // ---------- tips tour: find the outermost tip, approach it, circle while spiralling in ----------
            if !tip_init {
                tip_init = true;
                // probe the surface from outside along many directions; take the outermost points
                let c3 = pl.center3();
                let cam_dir = unit3(sub3(pl.v, c3));
                let mut cands: Vec<(f64, V3)> = Vec::new();
                let nd = 600;
                for k in 0..nd {
                    let z = 1.0 - 2.0 * (k as f64 + 0.5) / nd as f64;
                    let ang = k as f64 * 2.399963;
                    let d = [(1.0 - z * z).sqrt() * ang.cos(), z, (1.0 - z * z).sqrt() * ang.sin()];
                    let start = add3(c3, mul3(d, r4));
                    if let Some(th) = pl.march(start, mul3(d, -1.0), r4, 1e-4) {
                        cands.push((r4 - th, d));
                    }
                }
                cands.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
                // among the outermost 5%, take the one facing the camera most (smallest turn)
                let top = (cands.len() / 20).max(1);
                let (rho, d) = cands[..top]
                    .iter()
                    .copied()
                    .max_by(|x, y| dot3(x.1, cam_dir).partial_cmp(&dot3(y.1, cam_dir)).unwrap())
                    .unwrap();
                let tip = add3(c3, mul3(d, rho));
                eprintln!("tip at radius {:.3} (object radius {:.3})", rho, r_obj);
                // re-pivot on the tip so slice rotations (if any) turn about it
                pl.q = pl.to4(tip);
                pl.v = sub3(pl.v, tip);
                tip_axis = d;
                let (e1, e2) = basis(d);
                tip_e1 = e1;
                tip_e2 = e2;
                let rel = pl.v;
                let dist = norm3(rel);
                tip_d0 = dist;
                tip_eps = (dot3(rel, d) / dist).clamp(-1.0, 1.0).asin();
                tip_phi = dot3(rel, e2).atan2(dot3(rel, e1));
            }
            let (b1, b2, b3) = (bnd[0], bnd[1], bnd[2]);
            // distance to the tip: approach to 0.35 r, then spiral in to 0.06 r while circling
            let d_c0 = 0.35 * r_obj;
            let d_c1 = 0.06 * r_obj;
            let dd = if t < b2 {
                let u = smoothstep(b1, b2, t);
                (tip_d0.ln() + (d_c0.ln() - tip_d0.ln()) * u).exp()
            } else {
                let u = smoothstep(b2, b3, t);
                (d_c0.ln() + (d_c1.ln() - d_c0.ln()) * u).exp()
            };
            // circle: angular speed ramps up over the approach
            tip_phi += a.circle * smoothstep(b1, b2, t) * dt;
            // elevation eases toward 35° above the tip's "horizon"; rise if a wall gets too close
            let k_e = 1.0 - (-0.8 * dt).exp();
            tip_eps += (35f64.to_radians() - tip_eps) * k_e;
            let place = |phi: f64, eps: f64| -> V3 {
                let h = add3(mul3(tip_e1, phi.cos()), mul3(tip_e2, phi.sin()));
                add3(mul3(h, eps.cos() * dd), mul3(tip_axis, eps.sin() * dd))
            };
            let mut cam = place(tip_phi, tip_eps);
            for _ in 0..10 {
                if pl.de3(cam) >= 0.25 * dd {
                    break;
                }
                tip_eps = (tip_eps + 0.05).min(1.4);
                cam = place(tip_phi, tip_eps);
            }
            // look slightly below the tip point so the tip's body fills the view
            let look_at = mul3(tip_axis, -0.3 * dd);
            pl.v = cam;
            let l_new = unit3(sub3(look_at, cam));
            let kl = 1.0 - (-3.0 * dt).exp();
            pl.l = unit3(add3(pl.l, mul3(sub3(l_new, pl.l), kl)));
            pl.lt = pl.l;
            pl.dstar = pl.l;
            let up_t = unit3(sub3(tip_axis, mul3(pl.l, dot3(tip_axis, pl.l))));
            let ku = 1.0 - (-1.5 * dt).exp();
            pl.up = unit3(add3(pl.up, mul3(sub3(up_t, pl.up), ku)));
            s = pl.march(pl.v, pl.l, 4.0 * dd, 1e-3).unwrap_or(dd);
            s_alt = pl.de3(pl.v).max(1e-12);
            if t >= b3 {
                // hand over to the glide, focused on what we're looking at
                if let Some(ns) = pl.repivot(s) {
                    s = ns;
                    surface_mode = true;
                    seek_alt0 = s_alt;
                }
            }
        } else if !surface_mode {
            // ---------- establish / approach: orbit the object center ----------
            pl.rotate_camera(up, a.orbit * dt);
            pl.rotate_camera(right, 0.3 * a.orbit * wob[3].at(t) * dt);
            let sc = norm3(pl.v);
            let hit = pl.march(pl.v, pl.l, 2.0 * sc, 1e-3);
            if t >= t_ab {
                if let Some(th) = hit {
                    let t0 = *approach_t0.get_or_insert(th);
                    let u = smoothstep(t_ab, t_bc, t);
                    let target = (t0.ln() + (s_near.ln() - t0.ln()) * u).exp();
                    let new_sc = (sc - 0.15 * (th - target)).max(0.05 * r_obj);
                    pl.v = mul3(pl.l, -new_sc);
                }
            }
            s = hit.unwrap_or(sc);
            if t >= t_bc {
                if let Some(ns) = pl.repivot(s) {
                    s = ns;
                    surface_mode = true;
                }
            }
        } else {
            // ---------- surface flight + dive: terrain-following glide ----------
            // altitude = distance to the nearest wall (DE at the camera). Fly forward along the local
            // tangent, look forward-and-down, bank toward detail. Lowering the altitude in the dive
            // makes the camera descend, and inside a tube it centres itself between the walls.
            let ramp = if tips {
                1.0
            } else {
                smoothstep(t_bc, t_bc + 4.0, t).max(if from_view { 1.0 } else { 0.0 })
            };
            let alt = pl.de3(pl.v).max(1e-12);
            if !glide_init {
                glide_init = true;
                glide_alt0 = alt;
                let n0 = unit3(sub3(pl.v, pl.center3()));
                n_smooth = n0;
                heading = unit3(sub3(right, mul3(n0, dot3(right, n0))));
            }
            // per-tour glide controls: altitude target, detail/dive weight, cavity preference, speed
            let (w_d, cav_eff, speed_scale);
            if tips {
                let (b3, b4, b5) = (bnd[2], bnd[3], bnd[4]);
                let w_seek = 1.0 - smoothstep(b4 - 1.0, b4 + 2.0, t);
                let w_skim = smoothstep(b5 - 1.0, b5 + 3.0, t);
                let w_div = (1.0 - w_seek) * (1.0 - w_skim);
                if t < b4 {
                    // seek: settle to half the hand-over altitude, slow, strongly drawn to rough detail
                    let u = smoothstep(b3, b4, t);
                    alt_target = (seek_alt0.ln() + (0.5f64).ln() * u).exp();
                } else if t < b5 {
                    let a0 = *dive_alt0.get_or_insert(alt_target);
                    let tau = t - b4;
                    let eased = tau - 3.0 * (1.0 - (-tau / 3.0).exp());
                    alt_target = a0 * (-zr * eased.max(0.0)).exp();
                } else {
                    // skim: climb gently to 4x the dive's end altitude (off the f32 floor) and hold
                    let a_end = *skim_alt.get_or_insert(alt_target);
                    let u = smoothstep(b5, b5 + 4.0, t);
                    alt_target = a_end * (4f64.ln() * u).exp();
                }
                w_d = 0.85 * w_seek + 1.0 * w_div + 0.35 * w_skim;
                cav_eff = 0.25 * w_seek + a.cavity * w_div + 0.1 * w_skim;
                speed_scale = smoothstep(b3, b3 + 3.0, t) * (0.4 * w_seek + 0.7 * w_div + 1.3 * w_skim);
            } else {
                if t >= t_cd && !dive_started {
                    dive_started = true;
                    s_dive0 = alt_target;
                }
                alt_target = if dive_started {
                    let tau = t - t_cd;
                    let eased = tau - 3.0 * (1.0 - (-tau / 3.0).exp());
                    s_dive0 * (-zr * eased.max(0.0)).exp()
                } else {
                    // ease from wherever the approach left us to the cruising altitude
                    let u = smoothstep(t_bc, t_bc + 5.0, t).max(if from_view { 1.0 } else { 0.0 });
                    (glide_alt0.ln() + (alt_near.ln() - glide_alt0.ln()) * u).exp()
                };
                w_d = w_dive;
                cav_eff = 0.15 * w_surf + a.cavity * w_dive;
                speed_scale = ramp;
            }

            // two normals: the local one (nearest wall) drives the altitude hold; a steadied "up"
            // (blend of the radial direction from the object centre and a coarse local normal,
            // smoothed in time) orients the glide so spires and bumps don't swing the horizon
            let n_local = pl.normal(pl.v, 0.05 * alt);
            let n_coarse = pl.normal(pl.v, 0.7 * alt);
            let radial = unit3(sub3(pl.v, pl.center3()));
            let wr = 0.65 * (1.0 - w_d) + 0.1;
            let n_target = unit3(add3(mul3(radial, wr), mul3(n_coarse, 1.0 - wr)));
            let kn = 1.0 - (-1.5 * dt).exp();
            n_smooth = unit3(add3(n_smooth, mul3(sub3(n_target, n_smooth), kn)));
            let n = n_smooth;
            // heading: stay tangent, wander slowly, bank toward the best detail direction
            heading = unit3(sub3(heading, mul3(n, dot3(heading, n))));
            heading = rot3(heading, n, a.turn * wob[6].at(t) * dt);
            if fi % retarget_every == 0 {
                pl.retarget(s, cav_eff);
            }
            let want = sub3(pl.dstar, mul3(n, dot3(pl.dstar, n)));
            if norm3(want) > 1e-6 {
                let kb = 1.0 - (-a.steer * (0.5 + w_d) * dt).exp();
                heading = unit3(add3(heading, mul3(sub3(unit3(want), heading), kb)));
            }

            // altitude hold (push away from / toward the nearest wall)
            let ka = 1.0 - (-2.0 * dt).exp();
            let mut p_new = add3(pl.v, mul3(n_local, (alt_target - alt) * ka));
            // forward motion, speed ∝ altitude so it reads the same at every depth
            let speed = a.strafe * speed_scale * alt;
            // obstacle ahead: shorten the step and climb a little (the look direction stays level)
            let mut climb = 0.0;
            let mut step = mul3(heading, speed * dt);
            for _ in 0..5 {
                if pl.de3(add3(p_new, add3(step, mul3(n_local, climb)))) > 0.5 * alt_target.min(alt) {
                    break;
                }
                step = mul3(step, 0.5);
                climb += 0.25 * alt;
            }
            step = add3(step, mul3(n_local, climb));
            // leaving the surface (flying off an edge): bend the heading down to wrap around it
            if pl.de3(add3(p_new, step)) > 1.3 * alt.max(alt_target) {
                heading = unit3(sub3(heading, mul3(n_local, 0.3)));
            }
            p_new = add3(p_new, step);
            if pl.de3(p_new) > 0.0 {
                pl.v = p_new;
            }
            // altitude hold stalled (DE gradient misleading near thin features): probe for the
            // wall along -n and descend straight toward it
            if alt > 1.3 * alt_target {
                let a_now = pl.de3(pl.v);
                if a_now > 0.97 * alt {
                    if let Some(dw) = pl.march(pl.v, mul3(n_local, -1.0), 20.0 * alt, 1e-3) {
                        let go = (dw - alt_target).max(0.0) * 0.3;
                        let cand = add3(pl.v, mul3(n_local, -go));
                        if pl.de3(cand) > 0.3 * alt_target {
                            pl.v = cand;
                        }
                    }
                }
            }

            // look forward and down, blended toward the detail target in the dive
            let beta = (a.look_down + 15.0 * w_d).to_radians();
            let glide_dir = unit3(sub3(mul3(heading, beta.cos()), mul3(n, beta.sin())));
            let target_dir = unit3(add3(mul3(glide_dir, 1.0 - 0.5 * w_d), mul3(pl.dstar, 0.5 * w_d)));
            let kl = 1.0 - (-1.2 * dt).exp();
            pl.lt = unit3(add3(pl.lt, mul3(sub3(target_dir, pl.lt), kl)));
            pl.l = unit3(add3(pl.l, mul3(sub3(pl.lt, pl.l), kl)));
            match pl.repivot(4.0 * alt) {
                Some(ns) => s = ns,
                None => {
                    // looking into open space: turn the gaze and heading toward the nearest wall
                    let kk = 1.0 - (-2.5 * dt).exp();
                    let to_wall = mul3(n_local, -1.0);
                    pl.lt = unit3(add3(pl.lt, mul3(sub3(to_wall, pl.lt), kk)));
                    pl.l = unit3(add3(pl.l, mul3(sub3(pl.lt, pl.l), kk)));
                    heading = unit3(sub3(heading, mul3(n_local, 0.2 * kk)));
                }
            }
            // camera drift is replaced by the glide; keep the up vector level with the surface
            let up_t = unit3(sub3(n, mul3(pl.l, dot3(n, pl.l))));
            let ku = 1.0 - (-0.8 * dt).exp();
            pl.up = unit3(add3(pl.up, mul3(sub3(up_t, pl.up), ku)));
            s_alt = alt;
            if std::env::var("FLY_DEBUG").is_ok() && fi % 10 == 0 {
                eprintln!(
                    "dbg t {:.1} alt {:.2e} tgt {:.2e} r_cam {:.3} s {:.2e} climb {:.2e} stepfrac {:.2}",
                    t, alt, alt_target, norm3(sub3(pl.v, pl.center3())), s, climb, norm3(step) / (speed * dt).max(1e-30)
                );
            }
        }
        let _ = w_orbit;
        pl.up = unit3(sub3(pl.up, mul3(pl.l, dot3(pl.up, pl.l))));

        // iterations grow with zoom depth below the surface-flight altitude
        let depth = (alt_near / s_alt).log10().max(0.0);
        pl.bulb.max_iter = (a.iters + a.iters_per_decade * depth).round() as u32;

        // diagnostic: FLY_CPU_AT=<frame> also renders that frame on the CPU in f64 (grey shading)
        if std::env::var("FLY_CPU_AT").ok().and_then(|v| v.parse::<usize>().ok()) == Some(fi) {
            let extra: u32 = std::env::var("FLY_CPU_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let mut pl2 = Planner { bulb: pl.bulb, frame: pl.frame, q: pl.q, v: pl.v, l: pl.l, lt: pl.lt, dstar: pl.dstar, up: pl.up, rng: Rng(1) };
            pl2.bulb.max_iter += extra;
            cpu_reference(&pl2, &a, &format!("cpu_f64_{fi:05}_it{extra}.ppm"));
        }
        let mut u = uniforms(&pl, &a, rh, r4);
        let integer_power = (pl.bulb.power - pl.bulb.power.round()).abs() < 1e-9;
        let hp = integer_power
            && match a.precision.as_str() {
                "double" => true,
                "single" => false,
                _ => s_alt.min(s) < 3e-3,
            };
        u.fx2[0] = hp as u32 as f32;
        u.fx2[1] = 1.0; // df64 'one' (opaque to the shader optimiser)
        if std::env::var("FLY_GREY").is_ok() {
            u.color[2] = 1.0;
            u.fx[2] = 0.0;
            u.fx[3] = 0.0;
        }
        u.color[0] = (a.shift as f64 + a.color_cycle * t).rem_euclid(1.0) as f32;
        let px = renderer.render(&u, a.gpu_budget, a.gpu_duty);
        let out = if a.ss > 1 { downsample(&px, rw, rh, a.ss) } else { px };
        match &mut ff {
            Some(child) => child.stdin.as_mut().unwrap().write_all(&out).expect("ffmpeg pipe"),
            None => write_ppm(&format!("{}/frame{:05}.ppm", a.frames.as_ref().unwrap(), fi), &out, a.w, a.h),
        }

        if fi % 30 == 0 || fi + 1 == nframes {
            let el = t_start.elapsed().as_secs_f64();
            let eta = el / (fi + 1) as f64 * (nframes - fi - 1) as f64;
            eprintln!(
                "frame {:>5}/{}  t {:>5.1}s  {:<9}  altitude {:.3e}  iters {:>3}{}  {:.2} s/frame  ETA {:.0}s",
                fi + 1,
                nframes,
                t,
                phase_name,
                if surface_mode { s_alt } else { s },
                pl.bulb.max_iter,
                if hp { " df64" } else { "" },
                el / (fi + 1) as f64,
                eta
            );
        }
    }
    if let Some(mut child) = ff {
        drop(child.stdin.take());
        child.wait().unwrap();
        eprintln!("wrote {}", a.out);
    }
}

fn uniforms(pl: &Planner, a: &Args, rh: u32, r4: f64) -> Uniforms {
    let f = &pl.frame;
    let cols: [[f64; 4]; 3] = [f.col(0), f.col(1), f.col(2)];
    let proj: V3 = std::array::from_fn(|k| dot4(pl.q, cols[k]));
    let perp2 = dot4(pl.q, pl.q) - dot3(proj, proj);
    let rad2 = r4 * r4 - perp2;
    let bound = if rad2 > 0.0 {
        [-proj[0] as f32, -proj[1] as f32, -proj[2] as f32, rad2.sqrt() as f32]
    } else {
        [0.0, 0.0, 0.0, -1.0]
    };
    let right = unit3(cross3(pl.l, pl.up));
    let up = cross3(right, pl.l);
    let f4 = |x: V4| x.map(|v| v as f32);
    let f3w = |x: V3, w: f32| [x[0] as f32, x[1] as f32, x[2] as f32, w];
    let b = &pl.bulb;
    let (o_hi, o_lo) = hyperjulia::uniforms::split_hi_lo(pl.q);
    Uniforms {
        origin: o_hi,
        origin_lo: o_lo,
        fx2: [0.0; 4],
        a1: f4(cols[0]),
        a2: f4(cols[1]),
        a3: f4(cols[2]),
        cparam: f4(b.c),
        bparam: [0.0; 4],
        view: [a.w as f32 / a.h as f32, 1.5, (b.max_iter as f64 + a.render_iters) as f32, b.kind.algebra_id()],
        color: [a.shift, a.density, 4.0, 1.0],
        misc: [rh as f32, 3.0, 0.0, a.fudge.unwrap_or(if b.kind == BulbKind::Tessa { 0.7 } else { 0.9 }) as f32],
        cam_pos: f3w(pl.v, 1.0),
        cam_fwd: f3w(pl.l, (25f32).to_radians().tan()),
        cam_right: f3w(right, 500.0),
        cam_up: f3w(up, 0.0),
        bound,
        misc2: [0.0, 2.0, 0.0, a.exposure as f32],
        fx: [b.power as f32, b.mandel as u32 as f32, a.shadows as u32 as f32, a.ao as u32 as f32],
    }
}

/// Reference render in f64 on the CPU: same camera, sphere tracing with the CPU DE,
/// grey diffuse shading. Used to tell f32 precision loss apart from genuine smoothness.
fn cpu_reference(pl: &Planner, a: &Args, path: &str) {
    let (w, h) = (a.w, a.h);
    let right = unit3(cross3(pl.l, pl.up));
    let up = cross3(right, pl.l);
    let tf = (25f64).to_radians().tan();
    let lgt = unit3(add3(add3(mul3(up, 0.7), mul3(pl.l, -0.5)), mul3(right, 0.4)));
    let pix = 2.0 * tf / h as f64;
    let mut img = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let sx = (2.0 * (x as f64 + 0.5) / w as f64 - 1.0) * w as f64 / h as f64;
            let sy = 1.0 - 2.0 * (y as f64 + 0.5) / h as f64;
            let rd = unit3(add3(pl.l, mul3(add3(mul3(right, sx), mul3(up, sy)), tf)));
            let mut t = 0.0;
            let mut hit = false;
            for _ in 0..800 {
                let d = pl.de3(add3(pl.v, mul3(rd, t)));
                if d < pix * t.max(1e-12) {
                    hit = true;
                    break;
                }
                t += d * 0.9;
                if t > 50.0 * norm3(pl.v).max(1e-6) {
                    break;
                }
            }
            let g = if hit {
                let p = add3(pl.v, mul3(rd, t));
                let mut n = pl.normal(p, 1.5 * pix * t);
                if dot3(n, rd) > 0.0 {
                    n = mul3(n, -1.0);
                }
                (0.15 + 0.85 * dot3(n, lgt).max(0.0)) * 0.8
            } else {
                0.05
            };
            let v = (g.clamp(0.0, 1.0) * 255.0) as u8;
            let i = ((y * w + x) * 4) as usize;
            img[i..i + 3].copy_from_slice(&[v, v, v]);
        }
    }
    write_ppm(path, &img, w, h);
}

fn downsample(px: &[u8], w: u32, h: u32, ss: u32) -> Vec<u8> {
    let (ow, oh) = (w / ss, h / ss);
    let mut out = vec![0u8; (ow * oh * 4) as usize];
    let n = (ss * ss) as u32;
    for y in 0..oh {
        for x in 0..ow {
            for c in 0..4 {
                let mut acc = 0u32;
                for dy in 0..ss {
                    for dx in 0..ss {
                        acc += px[(((y * ss + dy) * w + x * ss + dx) * 4 + c) as usize] as u32;
                    }
                }
                out[((y * ow + x) * 4 + c) as usize] = (acc / n) as u8;
            }
        }
    }
    out
}

fn write_ppm(path: &str, rgba: &[u8], w: u32, h: u32) {
    let mut v = format!("P6 {w} {h} 255\n").into_bytes();
    for p in rgba.chunks(4) {
        v.extend_from_slice(&p[..3]);
    }
    std::fs::write(path, v).unwrap();
}
