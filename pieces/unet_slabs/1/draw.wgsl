// Draw half of unet_slabs@1: renders all 18 Stable Diffusion 1.5 U-Net slabs with
// Viridis activation maps on top (+Y) faces, matte dark sides, cross-attention and
// bronze selection frames, native pick@1 IDs, and 12 horizontal skip-connection ribbons.

const SLAB_COUNT: u32 = 18u;
const SLAB_VALUE_COUNT: u32 = 29952u;
const EDGE_DEPTH_BIAS: f32 = 0.00035;
const SKIP_DEPTH_BIAS: f32 = 0.00025;

// Palette matching site/unet.js LOOKS.panel and BRONZE.
const COL_FILL_TOP: vec3<f32> = vec3<f32>(0.0941, 0.0902, 0.0824);      // #181715
const COL_FILL_SIDE_A: vec3<f32> = vec3<f32>(0.0824, 0.0784, 0.0706);   // #151412
const COL_FILL_SIDE_B: vec3<f32> = vec3<f32>(0.0706, 0.0667, 0.0588);   // #12110f
const COL_EDGE: vec3<f32> = vec3<f32>(0.2392, 0.2353, 0.2235);          // #3d3c39
const COL_FRAME: vec3<f32> = vec3<f32>(0.9373, 0.9255, 0.9059);         // #efece7
const COL_BRONZE: vec3<f32> = vec3<f32>(0.7020, 0.5451, 0.3490);        // #b38b59
const COL_SKIP: vec3<f32> = vec3<f32>(0.5137, 0.5098, 0.4941);          // #83827e

// Exact slab geometry matching architecture.py and site/unet.js.
// SLAB_GEOM[i] = vec4(s, h, ex, ey)
var<private> SLAB_GEOM: array<vec4<f32>, 18> = array<vec4<f32>, 18>(
    vec4<f32>(2.600, 0.006, -2.95,  3.0000), //  0 latent
    vec4<f32>(2.600, 0.060, -2.95,  1.5752), //  1 conv_in
    vec4<f32>(2.600, 0.060, -2.95,  0.1233), //  2 down0
    vec4<f32>(1.300, 0.060, -2.95, -1.3585), //  3 down0.downsample
    vec4<f32>(1.300, 0.120, -2.95, -2.5524), //  4 down1
    vec4<f32>(0.650, 0.120, -2.95, -3.4884), //  5 down1.downsample
    vec4<f32>(0.650, 0.240, -2.95, -4.3253), //  6 down2
    vec4<f32>(0.325, 0.240, -2.95, -5.0033), //  7 down2.downsample
    vec4<f32>(0.325, 0.240, -2.95, -5.6017), //  8 down3
    vec4<f32>(0.325, 0.240,  0.00, -6.1207), //  9 mid
    vec4<f32>(0.325, 0.240,  2.95, -5.6017), // 10 up0
    vec4<f32>(0.650, 0.240,  2.95, -5.0033), // 11 up0.upsample
    vec4<f32>(0.650, 0.240,  2.95, -4.3253), // 12 up1
    vec4<f32>(1.300, 0.240,  2.95, -3.4884), // 13 up1.upsample
    vec4<f32>(1.300, 0.120,  2.95, -2.5524), // 14 up2
    vec4<f32>(2.600, 0.120,  2.95, -1.3585), // 15 up2.upsample
    vec4<f32>(2.600, 0.060,  2.95,  0.1233), // 16 up3
    vec4<f32>(2.600, 0.006,  2.95,  3.0000), // 17 conv_out
);

// Packed and spread Y heights for two-phase explode animation (cy, sy).
var<private> SLAB_STACK_Y: array<vec2<f32>, 18> = array<vec2<f32>, 18>(
    vec2<f32>( 1.4250,  1.4626), //  0 latent
    vec2<f32>( 1.3620,  1.0236), //  1 conv_in
    vec2<f32>( 1.2900,  0.7636), //  2 down0
    vec2<f32>( 1.1460,  0.2436), //  3 ds0
    vec2<f32>( 0.9120, -0.3664), //  4 down1
    vec2<f32>( 0.6480, -1.0064), //  5 ds1
    vec2<f32>( 0.2040, -1.8264), //  6 down2
    vec2<f32>(-0.3000, -2.7064), //  7 ds2
    vec2<f32>(-0.8040, -3.5864), //  8 down3
    vec2<f32>(-1.3080, -4.4664), //  9 mid
    vec2<f32>(-1.0560, -4.0264), // 10 up0
    vec2<f32>(-0.5520, -3.1464), // 11 us0
    vec2<f32>(-0.0480, -2.2664), // 12 up1
    vec2<f32>( 0.4560, -1.3864), // 13 us1
    vec2<f32>( 0.7800, -0.6864), // 14 up2
    vec2<f32>( 1.0440, -0.0464), // 15 us2
    vec2<f32>( 1.2180,  0.5036), // 16 up3
    vec2<f32>( 1.4070,  1.2566), // 17 conv_out
);

// SLAB_INFO[i] = vec4(res, offset, flags, slots)
// flags bit 0 = cross-attention slab (7 blocks), bit 1 = thin 4-ch plane (latent, conv_out)
var<private> SLAB_INFO: array<vec4<u32>, 18> = array<vec4<u32>, 18>(
    vec4<u32>(64u,     0u, 2u, 0u), //  0 latent
    vec4<u32>(64u,  4096u, 0u, 1u), //  1 conv_in
    vec4<u32>(64u,  8192u, 1u, 2u), //  2 down0 (attn)
    vec4<u32>(32u, 12288u, 0u, 1u), //  3 ds0
    vec4<u32>(32u, 13312u, 1u, 2u), //  4 down1 (attn)
    vec4<u32>(16u, 14336u, 0u, 1u), //  5 ds1
    vec4<u32>(16u, 14592u, 1u, 2u), //  6 down2 (attn)
    vec4<u32>( 8u, 14848u, 0u, 1u), //  7 ds2
    vec4<u32>( 8u, 14912u, 0u, 2u), //  8 down3
    vec4<u32>( 8u, 14976u, 1u, 0u), //  9 mid (attn)
    vec4<u32>( 8u, 15040u, 0u, 3u), // 10 up0
    vec4<u32>(16u, 15104u, 0u, 0u), // 11 us0
    vec4<u32>(16u, 15360u, 1u, 3u), // 12 up1 (attn)
    vec4<u32>(32u, 15616u, 0u, 0u), // 13 us1
    vec4<u32>(32u, 16640u, 1u, 3u), // 14 up2 (attn)
    vec4<u32>(64u, 17664u, 0u, 0u), // 15 us2
    vec4<u32>(64u, 21760u, 1u, 3u), // 16 up3 (attn)
    vec4<u32>(64u, 25856u, 2u, 0u), // 17 conv_out
);

// 12 horizontal skip connections: (src_idx, src_slot, dst_idx, dst_slot)
var<private> SKIP_DEFS: array<vec4<u32>, 12> = array<vec4<u32>, 12>(
    vec4<u32>(1u, 0u, 16u, 2u), // conv_in -> up3[2]
    vec4<u32>(2u, 0u, 16u, 1u), // down0[0] -> up3[1]
    vec4<u32>(2u, 1u, 16u, 0u), // down0[1] -> up3[0]
    vec4<u32>(3u, 0u, 14u, 2u), // ds0 -> up2[2]
    vec4<u32>(4u, 0u, 14u, 1u), // down1[0] -> up2[1]
    vec4<u32>(4u, 1u, 14u, 0u), // down1[1] -> up2[0]
    vec4<u32>(5u, 0u, 12u, 2u), // ds1 -> up1[2]
    vec4<u32>(6u, 0u, 12u, 1u), // down2[0] -> up1[1]
    vec4<u32>(6u, 1u, 12u, 0u), // down2[1] -> up1[0]
    vec4<u32>(7u, 0u, 10u, 2u), // ds2 -> up0[2]
    vec4<u32>(8u, 0u, 10u, 1u), // down3[0] -> up0[1]
    vec4<u32>(8u, 1u, 10u, 0u), // down3[1] -> up0[0]
);

struct SlabOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) item: u32,
    @location(2) @interpolate(flat) face_kind: u32,
}

struct LineOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(flat) item: u32,
}

fn hidden_pos() -> vec4<f32> {
    return vec4<f32>(0.0, 0.0, 2.0, 1.0);
}

fn ease_smooth(x_in: f32) -> f32 {
    let x = clamp(x_in, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

fn slab_center(i: u32) -> vec3<f32> {
    let g = SLAB_GEOM[i];
    let sy = SLAB_STACK_Y[i];
    let t = clamp(params.explode, 0.0, 1.0);
    let a = ease_smooth(t / 0.45);
    let u = clamp((t - 0.45) / 0.55, 0.0, 1.0);
    let bx = ease_smooth(u / 0.65);
    let by = ease_smooth((u - 0.20) / 0.80);
    let x = mix(0.0, g.z, bx);
    let y = mix(mix(sy.x, sy.y, a), g.w, by);
    return vec3<f32>(x, y, 0.0);
}

fn is_slab_active(i: u32) -> bool {
    let si = i32(i);
    return si == params.selected_slab || si == params.hovered_slab || pick::selected(i);
}

fn quad_uv(c: u32) -> vec2<f32> {
    var t = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    return t[min(c, 5u)];
}

fn quad_seg_corner(c: u32) -> vec2<f32> {
    var t = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0,  1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    return t[min(c, 5u)];
}

fn clip_near(a: ptr<function, vec4<f32>>, b: ptr<function, vec4<f32>>) -> bool {
    let za = (*a).z;
    let zb = (*b).z;
    if (za < 0.0 && zb < 0.0) {
        return false;
    }
    if (za < 0.0) {
        *a = mix(*a, *b, za / (za - zb));
    }
    if (zb < 0.0) {
        *b = mix(*b, *a, zb / (zb - za));
    }
    return true;
}

fn segment_quad(a_in: vec4<f32>, b_in: vec4<f32>, corner_idx: u32, width_px: f32) -> vec4<f32> {
    var a = a_in;
    var b = b_in;
    if (!clip_near(&a, &b)) {
        return hidden_pos();
    }
    let half_vp = 0.5 * caliper_view.viewport.zw;
    let sa = a.xy / a.w * half_vp;
    let sb = b.xy / b.w * half_vp;
    let seg_len = length(sb - sa);
    let dir = select(vec2<f32>(1.0, 0.0), (sb - sa) / seg_len, seg_len > 1e-6);
    let q = quad_seg_corner(corner_idx);
    let w = max(width_px, 1.0) * 0.5;
    let off = vec2<f32>(-dir.y, dir.x) * (q.y * w) + dir * select(-w, w, q.x > 0.5);
    let e = select(a, b, q.x > 0.5);
    return vec4<f32>(e.xy + off / half_vp * e.w, e.z, e.w);
}

fn slot_z_offset(slab_size: f32, slot_idx: u32, total_slots: u32) -> f32 {
    if (total_slots <= 1u) {
        return 0.0;
    }
    return (f32(slot_idx) - f32(total_slots - 1u) * 0.5) * slab_size * 0.3;
}

// ---- Pass 0: Solid 3-D slabs (6 faces x 6 vertices = 36 vertices per instance) ----

@vertex
fn slab_vs(@builtin(instance_index) i: u32, @builtin(vertex_index) v: u32) -> SlabOut {
    var out: SlabOut;
    out.item = i;
    out.uv = vec2<f32>(0.0, 0.0);
    out.face_kind = 1u;
    if (i >= SLAB_COUNT) {
        out.position = hidden_pos();
        return out;
    }
    let g = SLAB_GEOM[i];
    let hs = g.x * 0.5;
    let hh = g.y * 0.5;
    let center = slab_center(i);
    let face = v / 6u;
    let uv = quad_uv(v % 6u);
    let u = uv.x * 2.0 - 1.0;
    let w = uv.y * 2.0 - 1.0;

    var local = vec3<f32>(0.0, 0.0, 0.0);
    if (face == 0u) {
        // Top (+Y): u -> +X, w -> +Z (row 0 at -Z, row res-1 at +Z).
        local = vec3<f32>(u * hs, hh, w * hs);
        out.face_kind = 0u;
    } else if (face == 1u) {
        // Bottom (-Y)
        local = vec3<f32>(u * hs, -hh, -w * hs);
        out.face_kind = 2u;
    } else if (face == 2u) {
        // Front (+Z)
        local = vec3<f32>(u * hs, w * hh, hs);
        out.face_kind = 1u;
    } else if (face == 3u) {
        // Back (-Z)
        local = vec3<f32>(-u * hs, w * hh, -hs);
        out.face_kind = 2u;
    } else if (face == 4u) {
        // Right (+X)
        local = vec3<f32>(hs, w * hh, -u * hs);
        out.face_kind = 2u;
    } else {
        // Left (-X)
        local = vec3<f32>(-hs, w * hh, u * hs);
        out.face_kind = 1u;
    }

    out.uv = uv;
    out.position = camera::clip(center + local);
    return out;
}

@fragment
fn slab_fs(in: SlabOut) -> CaliperPicked {
    var out: CaliperPicked;
    var rgb = COL_FILL_SIDE_B;
    if (in.face_kind == 1u) {
        rgb = COL_FILL_SIDE_A;
    } else if (in.face_kind == 0u) {
        rgb = COL_FILL_TOP;
        if (counts.slab_values >= SLAB_VALUE_COUNT && counts.slab_meta >= SLAB_COUNT && in.item < SLAB_COUNT) {
            let info = SLAB_INFO[in.item];
            let res = info.x;
            let base = info.y;
            let col = min(u32(floor(clamp(in.uv.x, 0.0, 0.999999) * f32(res))), res - 1u);
            let row = min(u32(floor(clamp(in.uv.y, 0.0, 0.999999) * f32(res))), res - 1u);
            let elem = base + row * res + col;
            let stat = slab_meta[in.item];
            let span = max(stat.p99 - stat.p1, 1e-6);
            let t = clamp((slab_values[elem] - stat.p1) / span, 0.0, 1.0);
            rgb = colormap::viridis(t).rgb;
        }
    }
    out.color = vec4<f32>(rgb, 1.0);
    out.id = pick::id(in.item);
    return out;
}

// ---- Pass 1: Slab edges, cross-attention frames, and bronze selection outlines ----

fn top_corner(k: u32, hs: f32, y: f32) -> vec3<f32> {
    var pts = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let p = pts[k & 3u];
    return vec3<f32>(p.x * hs, y, p.y * hs);
}

@vertex
fn edge_vs(@builtin(instance_index) i: u32, @builtin(vertex_index) v: u32) -> LineOut {
    var out: LineOut;
    out.item = i;
    out.color = vec4<f32>(COL_EDGE, 1.0);
    if (i >= SLAB_COUNT) {
        out.position = hidden_pos();
        return out;
    }

    let g = SLAB_GEOM[i];
    let info = SLAB_INFO[i];
    let is_attn = (info.z & 1u) != 0u;
    let is_plane = (info.z & 2u) != 0u;
    let is_active = is_slab_active(i);

    let e = v / 6u;
    if (is_plane && e >= 4u) {
        out.position = hidden_pos();
        return out;
    }

    let hs = g.x * 0.5;
    let hh = g.y * 0.5;
    let center = slab_center(i);
    let dpr = max(caliper_view.time.z, 1.0);

    var p0 = vec3<f32>(0.0);
    var p1 = vec3<f32>(0.0);
    var width_px = 1.1 * dpr;

    if (e < 4u) {
        // Top outline (4 edges): bronze when selected/hovered, bright #efece7 for cross-attention, else #3d3c39.
        p0 = center + top_corner(e, hs, hh);
        p1 = center + top_corner(e + 1u, hs, hh);
        if (is_active) {
            out.color = vec4<f32>(COL_BRONZE, 1.0);
            width_px = 2.4 * dpr;
        } else if (is_attn) {
            out.color = vec4<f32>(COL_FRAME, 1.0);
            width_px = 1.8 * dpr;
        } else {
            out.color = vec4<f32>(COL_EDGE, 1.0);
            width_px = 1.1 * dpr;
        }
    } else if (e < 8u) {
        // Bottom perimeter (4 edges)
        let k = e - 4u;
        p0 = center + top_corner(k, hs, -hh);
        p1 = center + top_corner(k + 1u, hs, -hh);
        if (is_active) {
            out.color = vec4<f32>(COL_BRONZE, 0.85);
            width_px = 1.5 * dpr;
        } else {
            out.color = vec4<f32>(COL_EDGE, 0.72);
            width_px = 1.0 * dpr;
        }
    } else {
        // Vertical corners (4 edges)
        let k = e - 8u;
        p0 = center + top_corner(k, hs, hh);
        p1 = center + top_corner(k, hs, -hh);
        if (is_active) {
            out.color = vec4<f32>(COL_BRONZE, 0.95);
            width_px = 1.5 * dpr;
        } else {
            out.color = vec4<f32>(COL_EDGE, 0.95);
            width_px = 1.0 * dpr;
        }
    }

    var ca = camera::clip(p0);
    var cb = camera::clip(p1);
    let bias = select(EDGE_DEPTH_BIAS, EDGE_DEPTH_BIAS * 1.8, is_active);
    ca.z = ca.z - bias * ca.w;
    cb.z = cb.z - bias * cb.w;
    out.position = segment_quad(ca, cb, v % 6u, width_px);
    return out;
}

@fragment
fn edge_fs(in: LineOut) -> CaliperPicked {
    var out: CaliperPicked;
    out.color = in.color;
    out.id = pick::id(in.item);
    return out;
}

// ---- Pass 2: 12 horizontal skip-connection ribbons ----

@vertex
fn skip_vs(@builtin(instance_index) i: u32, @builtin(vertex_index) v: u32) -> LineOut {
    var out: LineOut;
    out.item = i;
    out.color = vec4<f32>(COL_SKIP, 0.9);
    if (i >= 12u) {
        out.position = hidden_pos();
        return out;
    }

    let fade = ease_smooth((clamp(params.explode, 0.0, 1.0) - 0.55) / 0.30);
    if (fade <= 0.001) {
        out.position = hidden_pos();
        return out;
    }

    let def = SKIP_DEFS[i];
    let src = def.x;
    let si = def.y;
    let dst = def.z;
    let di = def.w;

    let ga = SLAB_GEOM[src];
    let gb = SLAB_GEOM[dst];
    let ia = SLAB_INFO[src];
    let ib = SLAB_INFO[dst];

    let pa = slab_center(src);
    let pb = slab_center(dst);

    let a_world = vec3<f32>(pa.x + ga.x * 0.5, pa.y, slot_z_offset(ga.x, si, ia.w));
    let b_world = vec3<f32>(pb.x - gb.x * 0.5, pb.y, slot_z_offset(gb.x, di, ib.w));

    let highlighted = is_slab_active(src) || is_slab_active(dst);
    let dpr = max(caliper_view.time.z, 1.0);
    var width_px = 1.15 * dpr;
    if (highlighted) {
        out.color = vec4<f32>(COL_BRONZE, 0.98 * fade);
        width_px = 2.0 * dpr;
    } else {
        out.color = vec4<f32>(COL_SKIP, 0.88 * fade);
    }

    var ca = camera::clip(a_world);
    var cb = camera::clip(b_world);
    ca.z = ca.z - SKIP_DEPTH_BIAS * ca.w;
    cb.z = cb.z - SKIP_DEPTH_BIAS * cb.w;
    out.position = segment_quad(ca, cb, v % 6u, width_px);
    return out;
}

@fragment
fn skip_fs(in: LineOut) -> @location(0) vec4<f32> {
    return in.color;
}
