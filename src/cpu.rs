//! CPU (f64) mirror of the hyperbulb distance estimate, used by the flythrough planner.
//! Must stay consistent with `orbit_bulb` / `de` in fractal.wgsl.

pub type V3 = [f64; 3];
pub type V4 = [f64; 4];

#[derive(Clone, Copy, PartialEq)]
pub enum BulbKind {
    /// 4D hyperspherical bulb (algebra 3); w = 0 slice is the Mandelbulb.
    Hyper,
    /// Tessarine bulb (algebra 4): Hopf-coordinate power in idempotent coordinates.
    Tessa,
}

impl BulbKind {
    pub fn algebra_id(self) -> f32 {
        match self {
            BulbKind::Hyper => 3.0,
            BulbKind::Tessa => 4.0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Bulb {
    pub kind: BulbKind,
    pub power: f64,
    pub mandel: bool,
    pub c: V4,
    pub max_iter: u32,
}

const BAIL: f64 = 256.0;

pub fn bulb_pow(z: V4, n: f64) -> V4 {
    let r = norm4(z);
    if r < 1e-300 {
        return [0.0; 4];
    }
    let r3 = (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]).sqrt();
    let psi = z[3].atan2(r3);
    let theta = (z[2] / r3.max(1e-300)).clamp(-1.0, 1.0).acos();
    let phi = z[1].atan2(z[0]);
    let rn = r.powf(n);
    let st = (n * theta).sin();
    let cp = (n * psi).cos();
    [
        rn * cp * st * (n * phi).cos(),
        rn * cp * st * (n * phi).sin(),
        rn * cp * (n * theta).cos(),
        rn * (n * psi).sin(),
    ]
}

pub fn to_idem(p: V4) -> V4 {
    // bicomplex z1 + z2 j -> (z1 - i z2, z1 + i z2)
    [p[0] + p[3], p[1] - p[2], p[0] - p[3], p[1] + p[2]]
}

pub fn tbulb_pow(w: V4, n: f64) -> V4 {
    let a1 = (w[0] * w[0] + w[1] * w[1]).sqrt();
    let a2 = (w[2] * w[2] + w[3] * w[3]).sqrt();
    let r = (a1 * a1 + a2 * a2).sqrt();
    if r < 1e-300 {
        return [0.0; 4];
    }
    let chi = a2.atan2(a1);
    let al = w[1].atan2(w[0]);
    let be = w[3].atan2(w[2]);
    let rn = r.powf(n);
    let (c1, c2) = (rn * (n * chi).cos(), rn * (n * chi).sin());
    [c1 * (n * al).cos(), c1 * (n * al).sin(), c2 * (n * be).cos(), c2 * (n * be).sin()]
}

impl Bulb {
    /// Classic distance estimate (0 inside).
    pub fn de(&self, p: V4) -> f64 {
        match self.kind {
            BulbKind::Hyper => self.de_hyper(p),
            BulbKind::Tessa => self.de_tessa(p),
        }
    }

    fn de_tessa(&self, p: V4) -> f64 {
        let n = self.power;
        let s2 = std::f64::consts::SQRT_2;
        let mut z = to_idem(p);
        let c = if self.mandel { z } else { to_idem(self.c) };
        let mut dr = s2;
        for _ in 0..self.max_iter {
            let r = norm4(z);
            dr = n * r.max(1e-300).powf(n - 1.0) * dr + if self.mandel { s2 } else { 0.0 };
            let zn = tbulb_pow(z, n);
            z = [zn[0] + c[0], zn[1] + c[1], zn[2] + c[2], zn[3] + c[3]];
            let r2 = dot4(z, z);
            if r2 > BAIL {
                let r = r2.sqrt();
                return 0.5 * r * r.ln() / dr;
            }
        }
        0.0
    }

    fn de_hyper(&self, p: V4) -> f64 {
        let n = self.power;
        let c = if self.mandel { p } else { self.c };
        let mut z = p;
        let mut dr = 1.0;
        for _ in 0..self.max_iter {
            let r = norm4(z);
            dr = n * r.max(1e-300).powf(n - 1.0) * dr + if self.mandel { 1.0 } else { 0.0 };
            let zn = bulb_pow(z, n);
            z = [zn[0] + c[0], zn[1] + c[1], zn[2] + c[2], zn[3] + c[3]];
            let r2 = dot4(z, z);
            if r2 > BAIL {
                let r = r2.sqrt();
                return 0.5 * r * r.ln() / dr;
            }
        }
        0.0
    }
}

pub fn dot4(a: V4, b: V4) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn norm4(a: V4) -> f64 {
    dot4(a, a).sqrt()
}
pub fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn norm3(a: V3) -> f64 {
    dot3(a, a).sqrt()
}
pub fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul3(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn unit3(a: V3) -> V3 {
    mul3(a, 1.0 / norm3(a).max(1e-300))
}
pub fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
