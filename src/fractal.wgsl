// hyperjulia — 2D slices of 4D Julia-type sets.
//
// A screen point (s,t) maps to p = origin + scale*(s*a1 + t*a2) in R^4.
// Algebras:
//   0  C^2 family : z0 = p.xy, c = p.zw, z -> z^2 + c   (Julia & Mandelbrot are coordinate slices)
//   1  Quaternion : q0 = p,     c = cparam, q -> q^2 + c
//   2  Tessarine  : w0 = p,     c = cparam, w -> w^2 + c  (bicomplex, j^2 = -1;
//                   computed in idempotent coordinates as two independent complex maps)
//
// Distance estimate: we carry the two directional derivatives of the orbit along a1 and a2
// (exact product rule in each algebra), so the DE is in world units for ANY slice orientation.

struct U {
    origin: vec4f,
    a1: vec4f,
    a2: vec4f,
    cparam: vec4f,
    view: vec4f,   // aspect, scale, max_iter, algebra
    color: vec4f,  // shift, density, mode, edge_strength
    misc: vec4f,   // viewport height in px, unused...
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
    // (w, x, y, z) Hamilton product
    return vec4f(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}
// bicomplex w = z1 + z2 j  ->  idempotent (z1 - i z2, z1 + i z2)
fn to_idem(p: vec4f) -> vec4f {
    let z1 = p.xy;
    let z2 = p.zw;
    let iz2 = vec2f(-z2.y, z2.x);
    return vec4f(z1 - iz2, z1 + iz2);
}

struct Orbit {
    n: f32,       // iterations until escape (max_iter if bounded)
    r2: f32,      // |z|^2 at escape
    dnorm: f32,   // |dz/ds| , |dz/dt| combined
    escaped: bool,
    zfin: vec4f,
};

const BAIL: f32 = 1.0e4;

fn orbit_c2(p: vec4f, maxit: i32) -> Orbit {
    var z = p.xy;
    let c = p.zw;
    var da = u.a1.xy; let dca = u.a1.zw;
    var db = u.a2.xy; let dcb = u.a2.zw;
    var o: Orbit; o.escaped = false; o.n = f32(maxit);
    for (var i = 0; i < maxit; i++) {
        da = 2.0 * cmul(z, da) + dca;
        db = 2.0 * cmul(z, db) + dcb;
        z = cmul(z, z) + c;
        let r2 = dot(z, z);
        if (r2 > BAIL) { o.escaped = true; o.n = f32(i); o.r2 = r2; break; }
    }
    o.dnorm = max(length(da), length(db));
    o.zfin = vec4f(z, 0.0, 0.0);
    return o;
}

fn orbit_quat(p: vec4f, maxit: i32) -> Orbit {
    var q = p;
    let c = u.cparam;
    var da = u.a1;
    var db = u.a2;
    var o: Orbit; o.escaped = false; o.n = f32(maxit);
    for (var i = 0; i < maxit; i++) {
        // d(q^2) = q dq + dq q   (non-commutative product rule)
        da = qmul(q, da) + qmul(da, q);
        db = qmul(q, db) + qmul(db, q);
        q = qmul(q, q) + c;
        let r2 = dot(q, q);
        if (r2 > BAIL) { o.escaped = true; o.n = f32(i); o.r2 = r2; break; }
    }
    o.dnorm = max(length(da), length(db));
    o.zfin = q;
    return o;
}

fn orbit_tess(p: vec4f, maxit: i32) -> Orbit {
    // Product set K(c1) x K(c2): a point is outside iff either factor escapes.
    var w = to_idem(p);
    let c = to_idem(u.cparam);
    var da = to_idem(u.a1);
    var db = to_idem(u.a2);
    var o: Orbit; o.escaped = false; o.n = f32(maxit);
    for (var i = 0; i < maxit; i++) {
        da = vec4f(2.0 * cmul(w.xy, da.xy), 2.0 * cmul(w.zw, da.zw));
        db = vec4f(2.0 * cmul(w.xy, db.xy), 2.0 * cmul(w.zw, db.zw));
        w = vec4f(cmul(w.xy, w.xy) + c.xy, cmul(w.zw, w.zw) + c.zw);
        let r1 = dot(w.xy, w.xy);
        let r2 = dot(w.zw, w.zw);
        if (r1 > BAIL) {
            o.escaped = true; o.n = f32(i); o.r2 = r1;
            o.dnorm = max(length(da.xy), length(db.xy));
            o.zfin = w; return o;
        }
        if (r2 > BAIL) {
            o.escaped = true; o.n = f32(i); o.r2 = r2;
            o.dnorm = max(length(da.zw), length(db.zw));
            o.zfin = w; return o;
        }
    }
    // idempotent coords are scaled by sqrt(2) relative to (z1,z2); fine for coloring
    o.dnorm = max(length(da), length(db));
    o.zfin = w;
    return o;
}

fn palette(t: f32) -> vec3f {
    // IQ cosine palette
    let a = vec3f(0.5, 0.5, 0.5);
    let b = vec3f(0.5, 0.5, 0.5);
    let c = vec3f(1.0, 1.0, 1.0);
    let d = vec3f(0.00, 0.15, 0.30);
    return a + b * cos(6.28318 * (c * t + d));
}

@fragment
fn fs(in: VO) -> @location(0) vec4f {
    let aspect = u.view.x;
    let scale = u.view.y;
    let maxit = i32(u.view.z);
    let alg = i32(u.view.w);
    let s = in.uv.x * aspect;
    let t = in.uv.y;
    let p = u.origin + scale * (s * u.a1 + t * u.a2);

    var o: Orbit;
    if (alg == 0) { o = orbit_c2(p, maxit); }
    else if (alg == 1) { o = orbit_quat(p, maxit); }
    else { o = orbit_tess(p, maxit); }

    let mode = i32(u.color.z);
    var col: vec3f;
    if (o.escaped) {
        let r = sqrt(o.r2);
        let smooth_n = o.n + 1.0 - log2(max(log(r), 1e-6));
        // distance estimate in world units -> pixels
        let de = 0.5 * r * log(r) / max(o.dnorm, 1e-30);
        let px = de / (scale * 2.0 / u.misc.x); // DE in screen pixels
        let edge = clamp(pow(px * u.color.w, 0.4), 0.0, 1.0);
        if (mode == 0) {
            col = palette(smooth_n * u.color.y + u.color.x);
        } else if (mode == 1) {
            col = vec3f(edge);
        } else {
            col = palette(smooth_n * u.color.y + u.color.x) * edge;
        }
    } else {
        // interior: tint by final orbit position
        let z = o.zfin;
        col = 0.12 + 0.10 * palette(0.15 * atan2(z.y, z.x) + u.color.x + 0.5);
        if (mode == 1) { col = vec3f(0.0); }
    }
    return vec4f(col, 1.0);
}
