// ---------------- double-float ("df64") arithmetic ----------------
// A value is vec2f(hi, lo) with |lo| <= ulp(hi)/2, giving ~48 bits of precision on any GPU.
// Error-free transforms: two_sum (Knuth) and two_prod via Dekker splitting. (fma is not used:
// some drivers implement it unfused, which silently loses the product's error term.)

fn df(a: f32) -> vec2f { return vec2f(a, 0.0); }

// Shader compilers may legally rewrite (a + b) - a as b, which silently turns double-float back
// into single precision. Multiplying by `one()` (a uniform that is always 1.0) hides the algebra
// from the optimiser so the error terms survive.
fn one() -> f32 { return u.fx2.y; }

fn quick_two_sum(a: f32, b: f32) -> vec2f {
    let s = (a + b) * one();
    return vec2f(s, b - (s - a) * one());
}
fn two_sum(a: f32, b: f32) -> vec2f {
    let s = (a + b) * one();
    let bb = (s - a) * one();
    return vec2f(s, (a - (s - bb) * one()) + (b - bb));
}
fn split(a: f32) -> vec2f {
    let t = (4097.0 * a) * one();
    let d = (t - a) * one();
    let hi = (t - d) * one();
    return vec2f(hi, a - hi);
}
fn two_prod(a: f32, b: f32) -> vec2f {
    let p = (a * b) * one();
    let sa = split(a);
    let sb = split(b);
    let e = (((sa.x * sb.x - p) * one() + sa.x * sb.y) * one() + sa.y * sb.x) * one() + sa.y * sb.y;
    return vec2f(p, e);
}
fn df_add(a: vec2f, b: vec2f) -> vec2f {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    var r = quick_two_sum(s.x, s.y + t.x);
    return quick_two_sum(r.x, r.y + t.y);
}
fn df_neg(a: vec2f) -> vec2f { return -a; }
fn df_sub(a: vec2f, b: vec2f) -> vec2f { return df_add(a, -b); }
fn df_mul(a: vec2f, b: vec2f) -> vec2f {
    let p = two_prod(a.x, b.x);
    let e = p.y + (a.x * b.y + a.y * b.x);
    return quick_two_sum(p.x, e);
}
fn df_mulf(a: vec2f, b: f32) -> vec2f {
    let p = two_prod(a.x, b);
    let e = p.y + a.y * b;
    return quick_two_sum(p.x, e);
}
fn df_sqr(a: vec2f) -> vec2f { return df_mul(a, a); }
fn df_div(a: vec2f, b: vec2f) -> vec2f {
    let q1 = a.x / b.x;
    let r = df_sub(a, df_mulf(b, q1));
    let q2 = r.x / b.x;
    let r2 = df_sub(r, df_mulf(b, q2));
    let q3 = r2.x / b.x;
    return df_add(quick_two_sum(q1, q2), df(q3));
}
fn df_sqrt(a: vec2f) -> vec2f {
    if (a.x <= 0.0) { return vec2f(0.0); }
    let x = sqrt(a.x);
    // one Newton step in df: x + (a - x^2) / (2x)
    let r = df_sub(a, two_prod(x, x));
    return quick_two_sum(x, r.x / (2.0 * x));
}

// ---------------- trig-free bulb powers in df64 ----------------
// For integer n, angle multiplication is algebraic:
//   cos nθ = T_n(cos θ),  sin nθ = sin θ · U_{n-1}(cos θ),  e^{inφ} = ((x + i y)/ρ)^n
// Chebyshev T_n, U_{n-1} by recurrence; everything is +, ×, ÷, √.

struct Cheb { t: vec2f, s: vec2f };   // T_n(c) and U_{n-1}(c)

fn cheb(c: vec2f, n: i32) -> Cheb {
    let c2 = df_mulf(c, 2.0);
    var t0 = df(1.0);
    var t1 = c;
    var u0 = df(0.0);   // U_{-1}
    var u1 = df(1.0);   // U_0
    for (var k = 1; k < n; k++) {
        let t2 = df_sub(df_mul(c2, t1), t0);
        t0 = t1;
        t1 = t2;
        let u2 = df_sub(df_mul(c2, u1), u0);
        u0 = u1;
        u1 = u2;
    }
    var o: Cheb;
    o.t = t1;
    o.s = u1;
    return o;
}

// (re, im)^n for df complex numbers
struct DC { re: vec2f, im: vec2f };
fn dc_mul(a: DC, b: DC) -> DC {
    var o: DC;
    o.re = df_sub(df_mul(a.re, b.re), df_mul(a.im, b.im));
    o.im = df_add(df_mul(a.re, b.im), df_mul(a.im, b.re));
    return o;
}
fn dc_pow(z: DC, n: i32) -> DC {
    var r: DC;
    r.re = df(1.0);
    r.im = df(0.0);
    var b = z;
    var e = n;
    loop {
        if (e <= 0) { break; }
        if ((e & 1) == 1) { r = dc_mul(r, b); }
        b = dc_mul(b, b);
        e = e >> 1;
    }
    return r;
}
fn df_pown(x: vec2f, n: i32) -> vec2f {
    var r = df(1.0);
    var b = x;
    var e = n;
    loop {
        if (e <= 0) { break; }
        if ((e & 1) == 1) { r = df_mul(r, b); }
        b = df_mul(b, b);
        e = e >> 1;
    }
    return r;
}

const DF_TINY: f32 = 1e-30;

// hyperbulb power in df64: z = (x, y, z, w)
fn hb_pow_df(x: vec2f, y: vec2f, z: vec2f, w: vec2f, n: i32) -> array<vec2f, 4> {
    let rho2 = df_add(df_sqr(x), df_sqr(y));
    let r32 = df_add(rho2, df_sqr(z));
    let r2 = df_add(r32, df_sqr(w));
    var out: array<vec2f, 4>;
    if (r2.x < DF_TINY) { return out; }
    let r = df_sqrt(r2);
    let r3 = df_sqrt(r32);
    let rho = df_sqrt(rho2);
    // latitude ψ toward w: cos ψ = r3/r, sin ψ = w/r
    let cpsi = df_div(r3, r);
    let spsi = df_div(w, r);
    let chp = cheb(cpsi, n);
    let cos_npsi = chp.t;
    let sin_npsi = df_mul(spsi, chp.s);
    // polar θ from the z axis inside the 3D part
    var cos_nth = df(1.0);
    var sin_nth = df(0.0);
    if (r3.x > DF_TINY) {
        let cth = df_div(z, r3);
        let sth = df_div(rho, r3);
        let cht = cheb(cth, n);
        cos_nth = cht.t;
        sin_nth = df_mul(sth, cht.s);
    }
    // azimuth φ
    var e: DC;
    e.re = df(1.0);
    e.im = df(0.0);
    if (rho.x > DF_TINY) {
        var u: DC;
        u.re = df_div(x, rho);
        u.im = df_div(y, rho);
        e = dc_pow(u, n);
    }
    let rn = df_pown(r, n);
    let a = df_mul(rn, cos_npsi);
    let b = df_mul(a, sin_nth);
    out[0] = df_mul(b, e.re);
    out[1] = df_mul(b, e.im);
    out[2] = df_mul(a, cos_nth);
    out[3] = df_mul(rn, sin_npsi);
    return out;
}

// tessabulb power in df64, idempotent coordinates w = (z1, z2) = (a, b, c, d)
fn tb_pow_df(p0: vec2f, p1: vec2f, p2: vec2f, p3: vec2f, n: i32) -> array<vec2f, 4> {
    let a12 = df_add(df_sqr(p0), df_sqr(p1));
    let a22 = df_add(df_sqr(p2), df_sqr(p3));
    let r2 = df_add(a12, a22);
    var out: array<vec2f, 4>;
    if (r2.x < DF_TINY) { return out; }
    let r = df_sqrt(r2);
    let a1 = df_sqrt(a12);
    let a2 = df_sqrt(a22);
    let ch = cheb(df_div(a1, r), n);
    let cos_nchi = ch.t;
    let sin_nchi = df_mul(df_div(a2, r), ch.s);
    var e1: DC;
    e1.re = df(1.0);
    e1.im = df(0.0);
    if (a1.x > DF_TINY) {
        var u: DC;
        u.re = df_div(p0, a1);
        u.im = df_div(p1, a1);
        e1 = dc_pow(u, n);
    }
    var e2: DC;
    e2.re = df(1.0);
    e2.im = df(0.0);
    if (a2.x > DF_TINY) {
        var u: DC;
        u.re = df_div(p2, a2);
        u.im = df_div(p3, a2);
        e2 = dc_pow(u, n);
    }
    let rn = df_pown(r, n);
    let k1 = df_mul(rn, cos_nchi);
    let k2 = df_mul(rn, sin_nchi);
    out[0] = df_mul(k1, e1.re);
    out[1] = df_mul(k1, e1.im);
    out[2] = df_mul(k2, e2.re);
    out[3] = df_mul(k2, e2.im);
    return out;
}

// High-precision bulb orbit at slice point x (slice coords relative to the origin).
// origin is reconstructed as df(u.origin + u.origin_lo); the small offset x·a is exact enough in f32.
fn orbit_bulb_df(x: vec3f, maxit: i32) -> Orbit {
    let n = i32(round(u.fx.x));
    let nf = f32(n);
    let mandel = u.fx.y > 0.5;
    let tess = i32(u.view.w) == 4;
    let off = x.x * u.a1 + x.y * u.a2 + x.z * u.a3;
    var p: array<vec2f, 4>;
    for (var k = 0; k < 4; k++) {
        p[k] = df_add(quick_two_sum(u.origin[k], u.origin_lo[k]), df(off[k]));
    }
    var z = p;
    var c: array<vec2f, 4>;
    if (tess) {
        // to idempotent: (p0 + p3, p1 - p2, p0 - p3, p1 + p2)
        z[0] = df_add(p[0], p[3]);
        z[1] = df_sub(p[1], p[2]);
        z[2] = df_sub(p[0], p[3]);
        z[3] = df_add(p[1], p[2]);
        let ci = to_idem(u.cparam);
        for (var k = 0; k < 4; k++) { c[k] = df(ci[k]); }
    } else {
        for (var k = 0; k < 4; k++) { c[k] = df(u.cparam[k]); }
    }
    if (mandel) { c = z; }

    let s2 = select(1.0, 1.41421356, tess);
    var dr = s2;
    var o = new_orbit(maxit);
    var r2h = z[0].x * z[0].x + z[1].x * z[1].x + z[2].x * z[2].x + z[3].x * z[3].x;
    o.trap = select(r2h, 0.5 * r2h, tess);
    for (var i = 0; i < maxit; i++) {
        let r = sqrt(r2h);
        dr = nf * pow(max(r, 1e-20), nf - 1.0) * dr + select(0.0, s2, mandel);
        var zn: array<vec2f, 4>;
        if (tess) {
            zn = tb_pow_df(z[0], z[1], z[2], z[3], n);
        } else {
            zn = hb_pow_df(z[0], z[1], z[2], z[3], n);
        }
        for (var k = 0; k < 4; k++) { z[k] = df_add(zn[k], c[k]); }
        r2h = z[0].x * z[0].x + z[1].x * z[1].x + z[2].x * z[2].x + z[3].x * z[3].x;
        o.trap = min(o.trap, select(r2h, 0.5 * r2h, tess));
        if (r2h > BAIL_BULB) { o.escaped = true; o.n = f32(i); o.r2 = r2h; break; }
    }
    o.dr = dr;
    o.dmax = dr;
    o.zfin = vec4f(z[0].x, z[1].x, z[2].x, z[3].x);
    return o;
}
