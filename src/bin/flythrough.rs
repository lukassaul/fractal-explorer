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
  --seconds S         duration [30]
  --decades Z         zoom depth over the whole video, in powers of 10 [3]
  --tilt R            peak 4D slice rotation rate into w, rad/s [0.06]
  --drift R           peak camera orbit drift about the focus, rad/s [0.08]
  --steer R           how fast the gaze follows detail, 1/s [0.5]
  --clearance K       min (distance to nearest wall) / (view distance) [0.3]
  --breathe A         breathing: slide the slice along the hidden axis by A × view distance [0.25]
  --breathe-period S  breathing period in seconds [7]
  --tessa             use the tessarine bulb instead of the hyperbulb
  --power N           bulb power [8]
  --julia a,b,c,d     Julia-type hyperbulb with this c (default: Mandelbrot-type)
  --view FILE         start from a view saved in the app (\"Save view for flythrough\")
  --seed N            random seed for the start direction and motion [1]
  --ss N              supersampling factor [1]
  --iters N           base iterations [12]
  --iters-per-decade N  extra iterations per decade of zoom [3]
  --shadows 0|1  --ao 0|1   lighting toggles [1, 1]
  --density X  --shift X     orbit-trap colouring [0.03, 0.0]
  --frames DIR        write PPM frames to DIR instead of piping to ffmpeg
";

struct Args {
    out: String,
    w: u32,
    h: u32,
    fps: f64,
    seconds: f64,
    decades: f64,
    tilt: f64,
    drift: f64,
    steer: f64,
    clearance: f64,
    power: f64,
    breathe: f64,
    breathe_period: f64,
    tessa: bool,
    julia: Option<V4>,
    view: Option<String>,
    seed: u64,
    ss: u32,
    iters: f64,
    iters_per_decade: f64,
    shadows: bool,
    ao: bool,
    density: f32,
    shift: f32,
    frames: Option<String>,
}

fn parse_args() -> Args {
    let mut a = Args {
        out: "flythrough.mp4".into(),
        w: 1280,
        h: 720,
        fps: 30.0,
        seconds: 30.0,
        decades: 3.0,
        tilt: 0.06,
        drift: 0.08,
        steer: 0.5,
        clearance: 0.3,
        power: 8.0,
        breathe: 0.25,
        breathe_period: 7.0,
        tessa: false,
        julia: None,
        view: None,
        seed: 1,
        ss: 1,
        iters: 12.0,
        iters_per_decade: 3.0,
        shadows: true,
        ao: true,
        density: 0.03,
        shift: 0.0,
        frames: None,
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
        if k == "--tessa" {
            a.tessa = true;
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
            "--seconds" => a.seconds = num(&v),
            "--decades" => a.decades = num(&v),
            "--tilt" => a.tilt = num(&v),
            "--drift" => a.drift = num(&v),
            "--steer" => a.steer = num(&v),
            "--clearance" => a.clearance = num(&v),
            "--power" => a.power = num(&v),
            "--breathe" => a.breathe = num(&v),
            "--breathe-period" => a.breathe_period = num(&v),
            "--julia" => {
                let c: Vec<f64> = v.split(',').map(num).collect();
                a.julia = Some([c[0], c[1], c[2], c[3]]);
            }
            "--view" => a.view = Some(v),
            "--seed" => a.seed = num(&v) as u64,
            "--ss" => a.ss = num(&v) as u32,
            "--iters" => a.iters = num(&v),
            "--iters-per-decade" => a.iters_per_decade = num(&v),
            "--shadows" => a.shadows = num(&v) != 0.0,
            "--ao" => a.ao = num(&v) != 0.0,
            "--density" => a.density = num(&v) as f32,
            "--shift" => a.shift = num(&v) as f32,
            "--frames" => a.frames = Some(v),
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
    fn score(&self, dir: V3, s: f64) -> Option<f64> {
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
        Some(rough * (0.25 + open) * facing.sqrt() + 0.12 * center)
    }

    fn retarget(&mut self, s: f64) {
        let (t1, t2) = basis(self.l);
        let mut best = (f64::MIN, self.l);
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
            if let Some(sc) = self.score(dir, s) {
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
        let pitch = 0.2 + 0.6 * rng.next();
        v = mul3([pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()], 2.6);
    }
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
    let mut s = pl.repivot(norm3(v)).expect("the starting view does not look at the surface");
    let s0 = s;

    let wob: Vec<Wobble> = (0..5).map(|_| Wobble::new(&mut pl.rng)).collect();

    let (rw, rh) = (a.w * a.ss, a.h * a.ss);
    let renderer = Renderer::new(rw, rh);
    eprintln!("GPU: {}   render {}x{} -> {}x{}", renderer.adapter_name, rw, rh, a.w, a.h);

    let nframes = (a.seconds * a.fps).round() as usize;
    let dt = 1.0 / a.fps;
    let zr = a.decades * std::f64::consts::LN_10 / a.seconds;
    let retarget_every = ((a.fps / 5.0).round() as usize).max(1);
    let r4 = if pl.bulb.mandel { 2.0 } else { 0.5 * (1.0 + (1.0 + 4.0 * norm4(pl.bulb.c)).sqrt()) } * 1.02;

    // output sink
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

        // 1. subtle 4D slice rotation about the focus (planes x-w, y-w, depth-w)
        for (k, &(i, j)) in [(0usize, 3usize), (1, 3), (2, 3)].iter().enumerate() {
            pl.frame.rotate(i, j, a.tilt * wob[k].at(t) * dt);
        }
        pl.frame.reorthonormalize();

        // 1b. breathing: slide the slice along the hidden axis, amplitude ∝ view distance
        if a.breathe > 0.0 {
            let w = TAU / a.breathe_period.max(0.5);
            let d = a.breathe * s * ((w * (t + dt)).sin() - (w * t).sin());
            let h = pl.frame.col(3);
            for i in 0..4 {
                pl.q[i] += d * h[i];
            }
        }

        // 2. camera drift: orbit about the focus (yaw about up, pitch about right)
        let right = unit3(cross3(pl.l, pl.up));
        let up = pl.up;
        pl.rotate_camera(up, a.drift * wob[3].at(t) * dt);
        pl.rotate_camera(right, 0.5 * a.drift * wob[4].at(t) * dt);

        // 3. detail seeking: cone of probes, then two cascaded smoothing filters on the gaze
        if fi % retarget_every == 0 {
            pl.retarget(s);
        }
        let k = 1.0 - (-a.steer * dt * 2.0).exp();
        pl.lt = unit3(add3(pl.lt, mul3(sub3(pl.dstar, pl.lt), k)));
        let cam_world = pl.v;
        pl.l = unit3(add3(pl.l, mul3(sub3(pl.lt, pl.l), k)));
        pl.v = cam_world;
        if let Some(ns) = pl.repivot(s) {
            s = ns;
        }

        // 4. dolly in on the log-uniform schedule, keeping clearance from other walls
        let s_sched = s0 * (-zr * t).exp();
        let gain = (s / s_sched).powf(1.5).clamp(0.2, 4.0);
        let mut m = s * (1.0 - (-zr * dt).exp()) * gain;
        let mut moved = false;
        for _ in 0..6 {
            let cam_new = add3(pl.v, mul3(pl.l, m));
            if pl.de3(cam_new) >= a.clearance * (s - m) {
                pl.v = cam_new;
                s -= m;
                moved = true;
                break;
            }
            m *= 0.5;
        }
        if !moved {
            // boxed in: turn the gaze toward open space
            let g = pl.normal(pl.v, 0.01 * s);
            pl.lt = unit3(add3(pl.lt, mul3(g, 0.05)));
        }
        pl.up = unit3(sub3(pl.up, mul3(pl.l, dot3(pl.up, pl.l))));

        // 5. iterations grow with zoom depth
        let depth = (s0 / s).log10().max(0.0);
        pl.bulb.max_iter = (a.iters + a.iters_per_decade * depth).round() as u32;

        // 6. render
        let u = uniforms(&pl, &a, rh, r4);
        let px = renderer.render(&u);
        let out = if a.ss > 1 { downsample(&px, rw, rh, a.ss) } else { px };
        match &mut ff {
            Some(child) => child.stdin.as_mut().unwrap().write_all(&out).expect("ffmpeg pipe"),
            None => write_ppm(&format!("{}/frame{:05}.ppm", a.frames.as_ref().unwrap(), fi), &out, a.w, a.h),
        }

        if fi % 10 == 0 || fi + 1 == nframes {
            let el = t_start.elapsed().as_secs_f64();
            let eta = el / (fi + 1) as f64 * (nframes - fi - 1) as f64;
            eprintln!(
                "frame {:>5}/{}  zoom 10^{:.2}  view dist {:.3e}  iters {:>3}  {:.2} s/frame  ETA {:.0}s",
                fi + 1,
                nframes,
                depth,
                s,
                pl.bulb.max_iter,
                el / (fi + 1) as f64,
                eta
            );
        }
        if s < 2e-5 * s0.max(1.0) {
            eprintln!("note: below ~1e-5 the f32 shader runs out of precision (deep zoom comes later)");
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
    Uniforms {
        origin: f4(pl.q),
        a1: f4(cols[0]),
        a2: f4(cols[1]),
        a3: f4(cols[2]),
        cparam: f4(b.c),
        bparam: [0.0; 4],
        view: [a.w as f32 / a.h as f32, 1.5, b.max_iter as f32, b.kind.algebra_id()],
        color: [a.shift, a.density, 4.0, 1.0],
        misc: [rh as f32, 3.0, 0.0, 0.9],
        cam_pos: f3w(pl.v, 1.0),
        cam_fwd: f3w(pl.l, (25f32).to_radians().tan()),
        cam_right: f3w(right, 500.0),
        cam_up: f3w(up, 0.0),
        bound,
        misc2: [0.0, 2.0, 0.0, 0.0],
        fx: [b.power as f32, b.mandel as u32 as f32, a.shadows as u32 as f32, a.ao as u32 as f32],
    }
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
