// hyperjulia — 2D and 3D slices of 4D Julia-type sets.
//
// Slice coordinates x = (x0, x1, x2) map to p = origin + x0*a1 + x1*a2 + x2*a3 in R^4.
//   2D: x = scale*(s, t, 0)   (a3 unused)
//   3D: x = point along a camera ray, sphere-traced with a distance estimate (DE)
//
// Algebras:
//   0  C^2 family : z0 = p.xy, c = p.zw,  z -> z^2 + c
//   1  Quaternion : q0 = p,  q -> q^2 + b q + c   (b != 0, not parallel to Im c, breaks the SO(2) symmetry)
//   2  Tessarine  : w0 = p,  w -> w^2 + b w + c   (bicomplex j^2=-1, idempotent split into 2 complex maps)
//   3  Hyperbulb  : 4D Mandelbulb. Power n multiplies all three hyperspherical angles; the slice
//                   w = 0 is exactly the classic (White–Nylander) Mandelbulb. Mandel mode: c = p.
//                   Julia mode: z0 = p, c = cparam. Not an algebra, so it uses the classic DE.
//   4  Tessabulb  : tessarine bulb. In idempotent coords w = (z1, z2) = r (cos χ e^{iα}, sin χ e^{iβ})
//                   (Hopf coordinates); the power multiplies α, β AND the mixing angle χ by n,
//                   which couples the two complex factors (plain w^n would leave a product set).
//
// Every orbit carries the three directional derivatives dz/dx_k (exact product rule per algebra),
// i.e. the 4x3 Jacobian of the orbit w.r.t. slice coordinates. DE methods:
//   0  classic   : scalar running derivative dr <- (2|z|+|b|) dr (+1)   (Mandelbulb-style heuristic)
//   1  direction : max_k |dz/dx_k|                                         (what the 2D view used)
//   2  gradient  : G/|grad G| with grad G ∝ J^T z / |z|^2, plus level-set offset lambda

struct U {
    origin: vec4f,
    a1: vec4f,
    a2: vec4f,
    a3: vec4f,
    cparam: vec4f,
    bparam: vec4f,
    view: vec4f,      // aspect, scale(2D), max_iter, algebra
    color: vec4f,     // shift, density, mode, edge strength
    misc: vec4f,      // target height px, dim (2|3), de_method, fudge
    cam_pos: vec4f,   // xyz, eps factor
    cam_fwd: vec4f,   // xyz, tan(fov/2)
    cam_right: vec4f, // xyz, max steps
    cam_up: vec4f,    // xyz, level lambda
    bound: vec4f,     // bounding sphere center (slice coords), radius (<=0: empty)
    misc2: vec4f,     // clip on, clip axis, clip offset, exposure (3D; 0 = 1)
    fx: vec4f,        // bulb power, bulb mandel mode, soft shadows on, ambient occlusion on
    origin_lo: vec4f, // low part of the origin (origin + origin_lo = f64 origin), for df64
    fx2: vec4f,       // high precision (df64) bulbs on, -, -, -
};
@group(0) @binding(0) var<uniform> u: U;

struct VO {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VO {
    var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    var o: VO;
    o.pos = vec4f(p[i], 0.0, 1.0);
    o.uv = p[i];
    return o;
}

// ---------- algebra helpers ----------
fn cmul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
fn qmul(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}
// bicomplex w = z1 + z2 j  ->  idempotent (z1 - i z2, z1 + i z2)   (linear)
fn to_idem(p: vec4f) -> vec4f {
    let iz2 = vec2f(-p.w, p.z);
    return vec4f(p.xy - iz2, p.xy + iz2);
}

struct Orbit {
    n: f32,
    r2: f32,
    escaped: bool,
    g: vec3f,     // J^T z  (gradient direction of the potential, slice coords)
    dmax: f32,    // max_k |dz/dx_k|
    dr: f32,      // classic scalar running derivative
    zfin: vec4f,
    trap: f32,    // orbit trap: min |z|^2 over the orbit
};

const BAIL: f32 = 1.0e4;

fn new_orbit(maxit: i32) -> Orbit {
    var o: Orbit;
    o.n = f32(maxit);
    o.r2 = 0.0;
    o.escaped = false;
    o.g = vec3f(0.0);
    o.dmax = 1.0;
    o.dr = 1.0;
    o.zfin = vec4f(0.0);
    o.trap = 1.0e10;
    return o;
}

fn orbit_c2(p: vec4f, maxit: i32) -> Orbit {
    var z = p.xy;
    let c = p.zw;
    var d0 = u.a1.xy; var d1 = u.a2.xy; var d2 = u.a3.xy;
    let k0 = u.a1.zw; let k1 = u.a2.zw; let k2 = u.a3.zw;
    var dr = 1.0;
    var o = new_orbit(maxit);
    for (var i = 0; i < maxit; i++) {
        d0 = 2.0 * cmul(z, d0) + k0;
        d1 = 2.0 * cmul(z, d1) + k1;
        d2 = 2.0 * cmul(z, d2) + k2;
        dr = 2.0 * length(z) * dr + 1.0;
        z = cmul(z, z) + c;
        let r2 = dot(z, z);
        o.trap = min(o.trap, r2);
        if (r2 > BAIL) { o.escaped = true; o.n = f32(i); o.r2 = r2; break; }
    }
    o.g = vec3f(dot(z, d0), dot(z, d1), dot(z, d2));
    o.dmax = max(length(d0), max(length(d1), length(d2)));
    o.dr = dr;
    o.zfin = vec4f(z, 0.0, 0.0);
    return o;
}

fn orbit_quat(p: vec4f, maxit: i32) -> Orbit {
    var q = p;
    let c = u.cparam;
    let b = u.bparam;
    let rb = length(b);
    var d0 = u.a1; var d1 = u.a2; var d2 = u.a3;
    var dr = 1.0;
    var o = new_orbit(maxit);
    for (var i = 0; i < maxit; i++) {
        // d(q^2 + b q) = q dq + dq q + b dq   (non-commutative product rule)
        d0 = qmul(q, d0) + qmul(d0, q) + qmul(b, d0);
        d1 = qmul(q, d1) + qmul(d1, q) + qmul(b, d1);
        d2 = qmul(q, d2) + qmul(d2, q) + qmul(b, d2);
        dr = (2.0 * length(q) + rb) * dr;
        q = qmul(q, q) + qmul(b, q) + c;
        let r2 = dot(q, q);
        o.trap = min(o.trap, r2);
        if (r2 > BAIL) { o.escaped = true; o.n = f32(i); o.r2 = r2; break; }
    }
    o.g = vec3f(dot(q, d0), dot(q, d1), dot(q, d2));
    o.dmax = max(length(d0), max(length(d1), length(d2)));
    o.dr = dr;
    o.zfin = q;
    return o;
}

fn orbit_tess(p: vec4f, maxit: i32) -> Orbit {
    // Filled set = K1 x K2 (idempotent factors); outside iff either factor escapes.
    var w = to_idem(p);
    let c = to_idem(u.cparam);
    let b = to_idem(u.bparam);
    var d0 = to_idem(u.a1); var d1 = to_idem(u.a2); var d2 = to_idem(u.a3);
    var dr1 = 1.0; var dr2 = 1.0;
    let rb1 = length(b.xy); let rb2 = length(b.zw);
    var o = new_orbit(maxit);
    for (var i = 0; i < maxit; i++) {
        d0 = vec4f(2.0 * cmul(w.xy, d0.xy) + cmul(b.xy, d0.xy), 2.0 * cmul(w.zw, d0.zw) + cmul(b.zw, d0.zw));
        d1 = vec4f(2.0 * cmul(w.xy, d1.xy) + cmul(b.xy, d1.xy), 2.0 * cmul(w.zw, d1.zw) + cmul(b.zw, d1.zw));
        d2 = vec4f(2.0 * cmul(w.xy, d2.xy) + cmul(b.xy, d2.xy), 2.0 * cmul(w.zw, d2.zw) + cmul(b.zw, d2.zw));
        dr1 = (2.0 * length(w.xy) + rb1) * dr1;
        dr2 = (2.0 * length(w.zw) + rb2) * dr2;
        w = vec4f(cmul(w.xy, w.xy) + cmul(b.xy, w.xy) + c.xy, cmul(w.zw, w.zw) + cmul(b.zw, w.zw) + c.zw);
        let r1 = dot(w.xy, w.xy);
        let r2 = dot(w.zw, w.zw);
        o.trap = min(o.trap, 0.5 * (r1 + r2));
        if (r1 > BAIL) {
            o.escaped = true; o.n = f32(i); o.r2 = r1;
            o.g = vec3f(dot(w.xy, d0.xy), dot(w.xy, d1.xy), dot(w.xy, d2.xy));
            o.dmax = max(length(d0.xy), max(length(d1.xy), length(d2.xy)));
            o.dr = dr1; o.zfin = w;
            return o;
        }
        if (r2 > BAIL) {
            o.escaped = true; o.n = f32(i); o.r2 = r2;
            o.g = vec3f(dot(w.zw, d0.zw), dot(w.zw, d1.zw), dot(w.zw, d2.zw));
            o.dmax = max(length(d0.zw), max(length(d1.zw), length(d2.zw)));
            o.dr = dr2; o.zfin = w;
            return o;
        }
    }
    o.zfin = w;
    return o;
}

// 4D hyperspherical power: polar angle theta and azimuth phi as in the Mandelbulb,
// plus a latitude psi toward w (psi = 0 on the w = 0 hyperplane, so that slice is the Mandelbulb).
fn bulb_pow(z: vec4f, n: f32) -> vec4f {
    let r = length(z);
    if (r < 1e-20) { return vec4f(0.0); }
    let r3 = length(z.xyz);
    let psi = atan2(z.w, r3);
    let theta = acos(clamp(z.z / max(r3, 1e-20), -1.0, 1.0));
    let phi = atan2(z.y, z.x);
    let st = sin(n * theta);
    let u3 = vec3f(st * cos(n * phi), st * sin(n * phi), cos(n * theta));
    return pow(r, n) * vec4f(cos(n * psi) * u3, sin(n * psi));
}

const BAIL_BULB: f32 = 1.0e4;  // larger bailout = smoother DE across iteration bands

fn orbit_bulb(p: vec4f, maxit: i32) -> Orbit {
    let n = u.fx.x;
    let mandel = u.fx.y > 0.5;
    var z = p;
    var c = u.cparam;
    if (mandel) { c = p; }
    var dr = 1.0;
    var o = new_orbit(maxit);
    o.trap = dot(z, z);
    for (var i = 0; i < maxit; i++) {
        let r = length(z);
        dr = n * pow(max(r, 1e-20), n - 1.0) * dr + select(0.0, 1.0, mandel);
        z = bulb_pow(z, n) + c;
        let r2 = dot(z, z);
        o.trap = min(o.trap, r2);
        if (r2 > BAIL_BULB) { o.escaped = true; o.n = f32(i); o.r2 = r2; break; }
    }
    o.dr = dr;
    o.dmax = dr;
    o.zfin = z;
    return o;
}

fn tbulb_pow(w: vec4f, n: f32) -> vec4f {
    let a1 = length(w.xy);
    let a2 = length(w.zw);
    let r = sqrt(a1 * a1 + a2 * a2);
    if (r < 1e-20) { return vec4f(0.0); }
    let chi = atan2(a2, a1);
    let al = atan2(w.y, w.x);
    let be = atan2(w.w, w.z);
    let rn = pow(r, n);
    return rn * vec4f(cos(n * chi) * vec2f(cos(n * al), sin(n * al)), sin(n * chi) * vec2f(cos(n * be), sin(n * be)));
}

fn orbit_tbulb(p: vec4f, maxit: i32) -> Orbit {
    // idempotent coordinates scale lengths by sqrt(2): dr starts at sqrt(2) so the DE is in slice units
    let n = u.fx.x;
    let mandel = u.fx.y > 0.5;
    var z = to_idem(p);
    var c = to_idem(u.cparam);
    if (mandel) { c = z; }
    let s2 = 1.41421356;
    var dr = s2;
    var o = new_orbit(maxit);
    o.trap = 0.5 * dot(z, z);
    for (var i = 0; i < maxit; i++) {
        let r = length(z);
        dr = n * pow(max(r, 1e-20), n - 1.0) * dr + select(0.0, s2, mandel);
        z = tbulb_pow(z, n) + c;
        let r2 = dot(z, z);
        o.trap = min(o.trap, 0.5 * r2);
        if (r2 > BAIL_BULB) { o.escaped = true; o.n = f32(i); o.r2 = r2; break; }
    }
    o.dr = dr;
    o.dmax = dr;
    o.zfin = z;
    return o;
}

fn orbit_at(x: vec3f) -> Orbit {
    let maxit = i32(u.view.z);
    let alg = i32(u.view.w);
    // high-precision path (src/df64.wgsl): integer-power bulbs in double-float arithmetic
    if (alg >= 3 && u.fx2.x > 0.5) { return orbit_bulb_df(x, maxit); }
    let p = u.origin + x.x * u.a1 + x.y * u.a2 + x.z * u.a3;
    if (alg == 0) { return orbit_c2(p, maxit); }
    if (alg == 1) { return orbit_quat(p, maxit); }
    if (alg == 2) { return orbit_tess(p, maxit); }
    if (alg == 3) { return orbit_bulb(p, maxit); }
    return orbit_tbulb(p, maxit);
}

fn de(o: Orbit) -> f32 {
    if (!o.escaped) { return 0.0; }
    var method = i32(u.misc.z);
    if (i32(u.view.w) >= 3) { method = 0; }   // bulbs: classic DE only
    let r = sqrt(o.r2);
    let lr = log(r);
    if (method == 0) { return 0.5 * r * lr / max(o.dr, 1e-30); }
    if (method == 1) { return 0.5 * r * lr / max(o.dmax, 1e-30); }
    // gradient: 0.5 * (G - lambda) / |grad G|,  G = log|z| / 2^(n+1)
    let lambda = u.cam_up.w;
    let gl = max(length(o.g), 1e-30);
    return 0.5 * (lr - lambda * exp2(min(o.n + 1.0, 120.0))) * o.r2 / gl;
}

fn palette(t: f32) -> vec3f {
    let a = vec3f(0.5, 0.5, 0.5);
    let b = vec3f(0.5, 0.5, 0.5);
    let c = vec3f(1.0, 1.0, 1.0);
    let d = vec3f(0.00, 0.15, 0.30);
    return a + b * cos(6.28318 * (c * t + d));
}

fn smooth_n(o: Orbit) -> f32 {
    var pw = 2.0;
    if (i32(u.view.w) >= 3) { pw = u.fx.x; }
    return o.n + 1.0 - log(max(log(sqrt(o.r2)), 1e-6)) / log(pw);
}

fn trap_color(o: Orbit) -> vec3f {
    return palette(sqrt(o.trap) * u.color.y * 60.0 + u.color.x);
}

fn de_at(x: vec3f) -> f32 {
    return de(orbit_at(x));
}

fn fd_normal(x: vec3f, h: f32) -> vec3f {
    let k = vec2f(1.0, -1.0);
    return normalize(
        k.xyy * de_at(x + k.xyy * h) + k.yyx * de_at(x + k.yyx * h) +
        k.yxy * de_at(x + k.yxy * h) + k.xxx * de_at(x + k.xxx * h) + vec3f(1e-20));
}

// soft shadow toward the light (penumbra from the closest DE approach)
fn soft_shadow(ro: vec3f, rd: vec3f, tmin: f32, tmax: f32) -> f32 {
    // step limits scale with tmax so shadows behave the same at every zoom depth
    var res = 1.0;
    var t = tmin;
    for (var i = 0; i < 48; i++) {
        let h = de_at(ro + rd * t);
        res = min(res, 10.0 * h / t);
        t += clamp(h, 0.001 * tmax, 0.1 * tmax);
        if (res < 0.005 || t > tmax) { break; }
    }
    return clamp(res, 0.0, 1.0);
}

// ambient occlusion: how much closer the surface is than the sample offset along the normal
fn calc_ao(p: vec3f, n: vec3f, scale: f32) -> f32 {
    var occ = 0.0;
    var sca = 1.0;
    for (var i = 0; i < 5; i++) {
        let h = scale * (0.01 + 0.05 * f32(i));
        let d = de_at(p + n * h);
        occ += (h - d) * sca;
        sca *= 0.7;
    }
    return clamp(1.0 - 3.0 * occ / scale, 0.0, 1.0);
}

fn sky(dir: vec3f) -> vec3f {
    let h = 0.5 + 0.5 * dot(dir, u.cam_up.xyz);
    return mix(vec3f(0.10, 0.09, 0.12), vec3f(0.55, 0.68, 0.90), h);
}

fn interior_color(o: Orbit) -> vec3f {
    let z = o.zfin;
    return 0.12 + 0.10 * palette(0.15 * atan2(z.y, z.x) + u.color.x + 0.5);
}

fn heat(t: f32) -> vec3f {
    let x = clamp(t, 0.0, 1.0);
    return clamp(vec3f(1.5 * x, 1.5 * x - 0.5, 0.5 - x + 1.5 * x * x * x), vec3f(0.0), vec3f(1.0));
}

// ---------------- 2D ----------------
fn render2d(s: f32, t: f32) -> vec3f {
    let scale = u.view.y;
    let o = orbit_at(vec3f(scale * s, scale * t, 0.0));
    let mode = i32(u.color.z);
    if (!o.escaped) {
        if (mode == 1) { return vec3f(0.0); }
        return interior_color(o);
    }
    let px = de(o) / (scale * 2.0 / u.misc.x);
    let edge = clamp(pow(max(px, 0.0) * u.color.w, 0.4), 0.0, 1.0);
    var base = palette(smooth_n(o) * u.color.y + u.color.x);
    if (mode == 4) { base = trap_color(o); }
    if (mode == 0 || mode == 4) { return base; }
    if (mode == 1) { return vec3f(edge); }
    return base * edge;
}

// ---------------- 3D ----------------
fn background(rd: vec3f) -> vec3f {
    let h = 0.5 + 0.5 * dot(rd, u.cam_up.xyz);
    return mix(vec3f(0.015, 0.015, 0.03), vec3f(0.07, 0.08, 0.12), h);
}

fn render3d(s: f32, t: f32) -> vec3f {
    let ro = u.cam_pos.xyz;
    let rd = normalize(u.cam_fwd.xyz + u.cam_fwd.w * (s * u.cam_right.xyz + t * u.cam_up.xyz));
    let bg = background(rd);
    let R = u.bound.w;
    if (R <= 0.0) { return bg; }

    // bounding sphere
    let oc = ro - u.bound.xyz;
    let bb = dot(oc, rd);
    let h = bb * bb - (dot(oc, oc) - R * R);
    if (h < 0.0) { return bg; }
    var t0 = max(-bb - sqrt(h), 0.0);
    var t1 = -bb + sqrt(h);
    if (t1 < 0.0) { return bg; }

    // cutaway: remove the half-space x[axis] > offset
    var cut_entry = false;
    if (u.misc2.x > 0.5) {
        let ax = i32(u.misc2.y);
        let off = u.misc2.z;
        let o_ax = ro[ax];
        let d_ax = rd[ax];
        if (o_ax > off) {
            if (d_ax >= 0.0) { return bg; }
            let tp = (off - o_ax) / d_ax;
            if (tp > t0) { t0 = tp; cut_entry = true; }
        } else if (d_ax > 0.0) {
            t1 = min(t1, (off - o_ax) / d_ax);
        }
        if (t0 > t1) { return bg; }
    }

    let pix = 2.0 * u.cam_fwd.w / u.misc.x;   // radians per pixel (approx.)
    let eps_k = u.cam_pos.w;
    let fudge = u.misc.w;
    let max_steps = i32(u.cam_right.w);
    let mode = i32(u.color.z);

    var tt = t0;
    var t_out = t0;      // last point known to be outside (d >= eps)
    var hit = false;
    var steps = 0;
    var o: Orbit;
    for (var i = 0; i < max_steps; i++) {
        steps = i + 1;
        o = orbit_at(ro + rd * tt);
        let d = de(o);
        // surface threshold = pixel footprint (relative floor only: absolute floors smoothed deep zooms)
        let eps = max(pix * tt, 1e-20) * eps_k;
        if (d < eps) { hit = true; break; }
        t_out = tt;
        tt += d * fudge;
        if (tt > t1) { break; }
    }

    if (mode == 3) {
        // diagnostic: step-count heatmap
        let st = f32(steps) / f32(max_steps);
        return heat(st) * select(0.5, 1.0, hit);
    }

    if (!hit) { return bg; }

    // cut face: the ray was already inside when it reached the cut plane
    if (cut_entry && steps == 1) {
        if (o.escaped) {
            return 0.6 * palette(smooth_n(o) * u.color.y + u.color.x);
        }
        return interior_color(o) * 2.2;
    }

    // bisection refinement between t_out (outside) and tt (inside / within eps)
    var lo = t_out;
    var hi = tt;
    for (var k = 0; k < 6; k++) {
        let mid = 0.5 * (lo + hi);
        let om = orbit_at(ro + rd * mid);
        if (de(om) < max(pix * mid, 1e-20) * eps_k) { hi = mid; } else { lo = mid; }
    }
    let ph = ro + rd * lo;
    let os = orbit_at(ph);

    // normal: analytic potential gradient where available, finite differences otherwise
    let hpix = max(pix * lo * eps_k, 1e-20);
    var n: vec3f;
    if (i32(u.view.w) >= 3 || length(os.g) < 1e-20) {
        n = fd_normal(ph, 1.5 * hpix);  // a few pixels wide: f32 finite differences get noisy below that
    } else {
        n = normalize(os.g);
    }
    if (dot(n, rd) > 0.0) { n = -n; }

    let L = normalize(0.7 * u.cam_up.xyz - 0.5 * u.cam_fwd.xyz + 0.4 * u.cam_right.xyz);
    let diff = max(dot(n, L), 0.0);
    let ndv = max(dot(n, -rd), 0.0);
    let spec = pow(max(dot(reflect(-L, n), -rd), 0.0), 40.0);
    let fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    // shading length scale: the object size when far away, the view distance when zoomed in
    let size = min(max(u.bound.w, 0.1), lo);

    var sh = 1.0;
    if (u.fx.z > 0.5 && diff > 0.0) {
        sh = soft_shadow(ph + n * 2.0 * hpix, L, 4.0 * hpix, 2.0 * size);
    }
    var ao = 1.0 - 0.6 * f32(steps) / f32(max_steps);
    if (u.fx.w > 0.5) {
        ao = calc_ao(ph, n, 0.25 * size);
    }

    var base: vec3f;
    if (mode == 4) {
        base = trap_color(os);
    } else if (os.escaped) {
        base = palette(smooth_n(os) * u.color.y + u.color.x);
    } else {
        base = palette(u.color.x + 0.3);
    }
    if (mode == 1) { base = vec3f(0.8); }
    var col = base * (0.30 * ao * sky(n) * 1.8 + 1.15 * diff * sh * (0.45 + 0.55 * ao));
    col += vec3f(0.35 * spec * sh);
    col += fres * sky(reflect(rd, n)) * 0.45 * ao;
    let fog = exp(-0.04 * lo);
    return mix(bg, col, fog);
}

@fragment
fn fs(in: VO) -> @location(0) vec4f {
    let s = in.uv.x * u.view.x;
    let t = in.uv.y;
    var col: vec3f;
    if (u.misc.y > 2.5) {
        col = render3d(s, t);
        var e = u.misc2.w;
        if (e <= 0.0) { e = 1.0; }
        // exposure with a soft shoulder so highlights don't clip hard
        let x = col * e;
        col = x / (1.0 + 0.25 * x);
        col = pow(clamp(col, vec3f(0.0), vec3f(1.0)), vec3f(0.9));
    } else {
        col = render2d(s, t);
    }
    return vec4f(col, 1.0);
}
