// Ray tracing in a weekend, ported from raytracing-c (itself from raytracing-nim,
// branch optimized) to Rust. Renders the random sphere scene to ray.tga.
//
//   RUSTFLAGS="-C target-cpu=native" cargo build --release
//   ./target/release/ray [samples] [--threads n]
//
// The math, the random numbers and the scene are those of raytracing-c, operation
// by operation and all in f32, so it writes the same image. Rust never fuses
// multiply-adds on its own, and tanf/powf come from the C library, as in C.
// No `unsafe` beyond the two libm declarations.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const W: usize = 1200;
const H: usize = 600;
const FAR: f32 = 1000000000.0;
const T_MIN: f32 = 0.01;

extern "C" {
    fn tanf(x: f32) -> f32;
    fn powf(x: f32, y: f32) -> f32;
}
fn tan_c(x: f32) -> f32 {
    unsafe { tanf(x) }
}
fn pow_c(x: f32, y: f32) -> f32 {
    unsafe { powf(x, y) }
}

#[derive(Clone, Copy)]
struct V3 {
    x: f32,
    y: f32,
    z: f32,
}

#[derive(Clone, Copy)]
struct Ray {
    a: V3,
    b: V3,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Lambertian,
    Metalic,
    Dielectric,
}

#[derive(Clone, Copy)]
struct Mat {
    kind: Kind,
    albedo: V3,
    param: f32, // fuzz or refraction
}

struct Cam {
    origin: V3,
    corner: V3,
    hor: V3,
    vert: V3,
    u: V3,
    v: V3,
    lens: f32,
}

// Vec
// ---

#[inline(always)]
fn vec(x: f32, y: f32, z: f32) -> V3 {
    V3 { x, y, z }
}
#[inline(always)]
fn add(a: V3, b: V3) -> V3 {
    vec(a.x + b.x, a.y + b.y, a.z + b.z)
}
#[inline(always)]
fn sub(a: V3, b: V3) -> V3 {
    vec(a.x - b.x, a.y - b.y, a.z - b.z)
}
#[inline(always)]
fn mul(a: V3, b: V3) -> V3 {
    vec(a.x * b.x, a.y * b.y, a.z * b.z)
}
#[inline(always)]
fn scale(v: V3, k: f32) -> V3 {
    vec(v.x * k, v.y * k, v.z * k)
}
#[inline(always)]
fn divk(v: V3, k: f32) -> V3 {
    vec(v.x / k, v.y / k, v.z / k)
}
#[inline(always)]
fn neg(v: V3) -> V3 {
    vec(0.0 - v.x, 0.0 - v.y, 0.0 - v.z)
}
#[inline(always)]
fn dot(a: V3, b: V3) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}
#[inline(always)]
fn cross(a: V3, b: V3) -> V3 {
    vec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}
#[inline(always)]
fn len(v: V3) -> f32 {
    dot(v, v).sqrt()
}
// not a plain normalize: the + 0.0001 is the Nim original's
#[inline(always)]
fn unit_of(v: V3) -> V3 {
    scale(v, 1.0 / (len(v) + 0.0001))
}
#[inline(always)]
fn reflect(v: V3, n: V3) -> V3 {
    sub(v, scale(n, dot(v, n) * 2.0))
}

const ZERO: V3 = V3 { x: 0.0, y: 0.0, z: 0.0 };
const ONE: V3 = V3 { x: 1.0, y: 1.0, z: 1.0 };

// Random
// ------
// A xorshift32 state; each pixel seeds its own from its index. A state is
// fresh until read: u reads it, next steps past it.

fn rng_hash(x: u32) -> u32 {
    let a = (x ^ (x >> 16)).wrapping_mul(2146121005);
    let b = (a ^ (a >> 15)).wrapping_mul(2221713035);
    b ^ (b >> 16)
}

#[inline(always)]
fn next(mut s: u32) -> u32 {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    s
}
#[inline(always)]
fn next2(s: u32) -> u32 {
    next(next(s))
}
#[inline(always)]
fn next3(s: u32) -> u32 {
    next(next(next(s)))
}

// rand(1f): the float in [0, 1) of a state
#[inline(always)]
fn u(s: u32) -> f32 {
    (s >> 8) as f32 / 16777216.0
}
fn at(h: u32, j: u32) -> f32 {
    u(rng_hash(h.wrapping_add(j)))
}

// the point in [-1, 1]^3 drawn from s, next(s) and next2(s)
#[inline(always)]
fn vec3_of(s: u32) -> V3 {
    let s1 = next(s);
    vec(2.0 * u(s) - 1.0, 2.0 * u(s1) - 1.0, 2.0 * u(next(s1)) - 1.0)
}
#[inline(always)]
fn vec2_of(s: u32) -> V3 {
    vec(2.0 * u(s) - 1.0, 2.0 * u(next(s)) - 1.0, 0.0)
}

// randInSphere and randInDisk: the state whose point is accepted (outside the
// unit ball, as in the old v3.nim), giving up after 64 redraws.
fn in_sphere(mut s: u32) -> u32 {
    for _ in 0..64 {
        let p = vec3_of(s);
        if dot(p, p) >= 1.0 {
            return s;
        }
        s = next3(s);
    }
    s
}
fn in_disk(mut s: u32) -> u32 {
    for _ in 0..64 {
        let p = vec2_of(s);
        if dot(p, p) >= 1.0 {
            return s;
        }
        s = next2(s);
    }
    s
}

// Camera
// ------

fn new_cam(from: V3, to: V3) -> Cam {
    let vup = vec(0.0, 1.0, 0.0);
    let dist = sub(from, to);
    let w = unit_of(dist);
    let uu = unit_of(cross(vup, w));
    let v = cross(w, uu);
    let fd = len(dist);
    let pi: f32 = 3.14159265;
    let hh = tan_c(20.0 * pi / 180.0 / 2.0);
    let hw = 2.0 * hh;
    // v points up; rows go top to bottom, so the corner is the top left and
    // the vertical span points down
    let corner = sub(add(sub(from, scale(uu, hw * fd)), scale(v, hh * fd)), scale(w, fd));
    let lens: f32 = 0.005;
    Cam {
        origin: from,
        corner,
        hor: scale(uu, hw * fd * 2.0),
        vert: scale(v, 0.0 - hh * fd * 2.0),
        u: uu,
        v,
        lens: lens / 2.0,
    }
}

// d: the randInDisk() point for the lens
#[inline(always)]
fn cam_ray(c: &Cam, pu: f32, pv: f32, d: V3) -> Ray {
    let offset = add(scale(c.u, d.x * c.lens), scale(c.v, d.y * c.lens));
    let uh = scale(c.hor, pu);
    let vv = sub(sub(scale(c.vert, pv), c.origin), offset);
    Ray { a: sub(c.origin, offset), b: add(c.corner, add(uh, vv)) }
}

// Scene
// -----
// Four flat arrays for the hot loop, then radius and material.

struct Scene {
    ox: Vec<f32>,
    oy: Vec<f32>,
    oz: Vec<f32>,
    rr: Vec<f32>,
    rad: Vec<f32>,
    mats: Vec<Mat>,
}

impl Scene {
    fn add_sphere(&mut self, o: V3, r: f32, m: Mat) {
        self.ox.push(o.x);
        self.oy.push(o.y);
        self.oz.push(o.z);
        self.rr.push(r * r);
        self.rad.push(r);
        self.mats.push(m);
    }
}

fn mat(kind: Kind, albedo: V3, param: f32) -> Mat {
    Mat { kind, albedo, param }
}

// a cell's material from its random numbers h + 3, h + 4, ..
fn pick_mat(mp: f32, h: u32) -> Mat {
    if mp < 0.8 {
        return mat(Kind::Lambertian, vec(at(h, 3) * at(h, 4), at(h, 5) * at(h, 6), at(h, 7) * at(h, 8)), 0.0);
    }
    if mp < 0.95 {
        return mat(
            Kind::Metalic,
            vec(0.5 * (at(h, 3) + 1.0), 0.5 * (at(h, 4) + 1.0), 0.5 * (at(h, 5) + 1.0)),
            0.01,
        );
    }
    mat(Kind::Dielectric, ZERO, 1.5)
}

// The ground, the kept cells from the last to the first, then the three big
// spheres: the order of the Bend scene, so a tie between two spheres goes the
// same way.
fn build_scene() -> Scene {
    let mut s = Scene { ox: vec![], oy: vec![], oz: vec![], rr: vec![], rad: vec![], mats: vec![] };
    s.add_sphere(vec(0.0, -1000.0, 0.0), 1000.0, mat(Kind::Lambertian, vec(0.5, 0.5, 0.5), 0.0));
    let tilt: f32 = 0.2;
    for k in (0..484u32).rev() {
        // the 22 x 22 grid, cell k at (k / 22 - 11, k % 22 - 11)
        let h = k * 16 + 1000;
        let mp = at(h, 0);
        let cx = (k / 22) as f32 - 11.0 + 0.9 + at(h, 1);
        let cz = (k % 22) as f32 - 11.0 + 0.9 + at(h, 2);
        let c = vec(cx, 0.2, cz);
        if len(sub(c, vec(4.0, 0.2, 0.0))) > 0.9 {
            let cy = 0.2 - tilt / 45.0 * len(c);
            s.add_sphere(vec(cx, cy, cz), 0.2, pick_mat(mp, h));
        }
    }
    s.add_sphere(vec(0.0, 1.0, 0.0), 1.0, mat(Kind::Dielectric, ZERO, 1.5));
    s.add_sphere(vec(-4.0, 1.0, 0.0), 1.0, mat(Kind::Lambertian, vec(0.4, 0.2, 0.1), 0.0));
    s.add_sphere(vec(4.0, 1.0, 0.0), 1.0, mat(Kind::Metalic, vec(0.7, 0.6, 0.5), 0.01));
    s
}

// Hits
// ----

// Per-thread scratch for the hit test's first pass.
struct Scratch {
    qbs: Vec<f32>,
    discs: Vec<f32>,
}

// The nearest sphere in (0.01, FAR): its index and t, or None on a miss. Same
// arithmetic as raytracing-c, in two passes. The first has no branches and
// walks zipped slices (no bounds checks), so LLVM vectorizes it.
#[inline(always)]
fn hit(sc: &Scene, tmp: &mut Scratch, r: &Ray) -> (Option<usize>, f32) {
    let a = r.a;
    let b = r.b;
    let qa = dot(b, b);
    let n = sc.ox.len();
    let (qbs, discs) = (&mut tmp.qbs[..n], &mut tmp.discs[..n]);
    for (((((qbo, disco), &ox), &oy), &oz), &rr) in
        qbs.iter_mut().zip(discs.iter_mut()).zip(&sc.ox).zip(&sc.oy).zip(&sc.oz).zip(&sc.rr)
    {
        let cx = a.x - ox;
        let cy = a.y - oy;
        let cz = a.z - oz;
        let qb = cx * b.x + cy * b.y + cz * b.z;
        let qc = cx * cx + cy * cy + cz * cz - rr;
        *qbo = qb;
        *disco = qb * qb - qa * qc;
    }
    let mut closest = FAR;
    let mut best = None;
    for (i, (&disc, &qb)) in discs.iter().zip(qbs.iter()).enumerate() {
        if disc > 0.0 {
            let sq = disc.sqrt();
            let tm = (0.0 - qb - sq) / qa;
            if tm > T_MIN && tm < closest {
                closest = tm;
                best = Some(i);
            } else {
                let tp = (0.0 - qb + sq) / qa;
                if tp > T_MIN && tp < closest {
                    closest = tp;
                    best = Some(i);
                }
            }
        }
    }
    (best, closest)
}

// Color
// -----

fn sky(d: V3) -> V3 {
    let t = 0.5 * (unit_of(d).y + 1.0);
    add(scale(ONE, 1.0 - t), scale(vec(0.5, 0.7, 1.0), t))
}

fn schlick(cosine: f32, ri: f32) -> f32 {
    let r0 = (1.0 - ri) / (1.0 + ri);
    let r = r0 * r0;
    r + (1.0 - r) * pow_c(1.0 - cosine, 5.0)
}

// Up to 49 bounces, then a last hit test, whose hit is black. Returns the color
// and the generator state, read and advanced.
fn color(sc: &Scene, tmp: &mut Scratch, mut ray: Ray, mut s: u32) -> (V3, u32) {
    let mut acc = ONE;
    for _ in 0..49 {
        let (hit_i, t) = hit(sc, tmp, &ray);
        let i = match hit_i {
            None => return (mul(acc, sky(ray.b)), s),
            Some(i) => i,
        };
        let b = ray.b;
        let p = add(ray.a, scale(b, t));
        let nrm = divk(sub(p, vec(sc.ox[i], sc.oy[i], sc.oz[i])), sc.rad[i]);
        let m = sc.mats[i];
        match m.kind {
            Kind::Lambertian => {
                let c = in_sphere(s);
                let target = add(add(p, nrm), vec3_of(c));
                ray = Ray { a: p, b: sub(target, p) };
                acc = mul(acc, m.albedo);
                s = next3(c);
            }
            Kind::Metalic => {
                let c = in_sphere(s);
                let d = add(reflect(unit_of(b), nrm), scale(vec3_of(c), m.param));
                s = next3(c);
                if dot(d, nrm) <= 0.0 {
                    return (ZERO, s);
                }
                ray = Ray { a: p, b: d };
                acc = mul(acc, m.albedo);
            }
            Kind::Dielectric => {
                let refraction = m.param;
                let bn = dot(b, nrm);
                let inside = bn > 0.0;
                let out = if inside { neg(nrm) } else { nrm };
                let ni = if inside { refraction } else { 1.0 / refraction };
                let cos0 = 0.0 - bn / len(b);
                let cosine = if inside { 0.0 - cos0 * refraction } else { cos0 };
                let nv = unit_of(b);
                let dt = dot(nv, out);
                let disc = 1.0 - ni * ni * (1.0 - dt * dt);
                let through = disc > 0.0 && u(s) > schlick(cosine, refraction);
                let d = if through {
                    sub(scale(sub(nv, scale(out, dt)), ni), scale(out, disc.sqrt()))
                } else {
                    reflect(b, nrm)
                };
                ray = Ray { a: p, b: d };
                s = next(s);
            }
        }
    }
    let (last, _) = hit(sc, tmp, &ray);
    (if last.is_none() { mul(acc, sky(ray.b)) } else { ZERO }, s)
}

fn to_byte(x: f32) -> u8 {
    ((255.99 * x.sqrt()) as u32 & 255) as u8
}

// Render
// ------

// One image line into px, as r, g, b bytes.
fn render_row(sc: &Scene, tmp: &mut Scratch, c: &Cam, y: usize, ns: u32, px: &mut [u8]) {
    for x in 0..W {
        let mut s = rng_hash((y * W + x + 1) as u32);
        let mut sum = ZERO;
        for _ in 0..ns {
            let d = in_disk(next2(s));
            let r = cam_ray(c, (x as f32 + u(s)) / W as f32, (y as f32 + u(next(s))) / H as f32, vec2_of(d));
            let (col, s2) = color(sc, tmp, r, next2(d));
            sum = add(sum, col);
            s = s2;
        }
        let m = divk(sum, ns as f32);
        px[x * 3] = to_byte(m.x);
        px[x * 3 + 1] = to_byte(m.y);
        px[x * 3 + 2] = to_byte(m.z);
    }
}

// targa stores rows bottom up, as b, g, r
fn write_tga(img: &[u8]) {
    let mut out = Vec::with_capacity(18 + W * H * 3);
    out.extend_from_slice(&[0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&[(W & 255) as u8, (W >> 8) as u8, (H & 255) as u8, (H >> 8) as u8, 24, 0]);
    for y in (0..H).rev() {
        for x in 0..W {
            let p = &img[(y * W + x) * 3..];
            out.extend_from_slice(&[p[2], p[1], p[0]]);
        }
    }
    if std::fs::write("ray.tga", &out).is_err() {
        eprintln!("cannot write ray.tga");
        std::process::exit(1);
    }
    println!("wrote ray.tga");
}

fn main() {
    let mut ns: u32 = 64;
    let mut threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--threads" && i + 1 < args.len() {
            i += 1;
            if let Ok(k) = args[i].parse::<usize>() {
                if k > 0 {
                    threads = k;
                }
            }
        } else if let Ok(k) = args[i].parse::<u32>() {
            if k > 0 {
                ns = k;
            }
        }
        i += 1;
    }
    println!("rendering {}x{} at {} samples per pixel", W, H, ns);
    let scene = build_scene();
    let cam = new_cam(vec(-1.0, 1.0, 18.0), vec(0.0, 1.0, -1.0));
    let mut img = vec![0u8; W * H * 3];
    let t0 = Instant::now();
    // Rows handed out one at a time from a shared counter, like OpenMP's
    // schedule(dynamic, 1). Each thread renders into its own buffer of
    // (row, pixels), copied into the image at the end.
    let next_row = AtomicUsize::new(0);
    let rows: Vec<Vec<(usize, Vec<u8>)>> = std::thread::scope(|sc| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                sc.spawn(|| {
                    let mut tmp = Scratch { qbs: vec![0.0; scene.ox.len()], discs: vec![0.0; scene.ox.len()] };
                    let mut done = Vec::new();
                    loop {
                        let y = next_row.fetch_add(1, Ordering::Relaxed);
                        if y >= H {
                            break;
                        }
                        let mut px = vec![0u8; W * 3];
                        render_row(&scene, &mut tmp, &cam, y, ns, &mut px);
                        done.push((y, px));
                    }
                    done
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    for (y, px) in rows.into_iter().flatten() {
        img[y * W * 3..(y + 1) * W * 3].copy_from_slice(&px);
    }
    println!("rendered in {} ms", t0.elapsed().as_millis());
    write_tga(&img);
}
