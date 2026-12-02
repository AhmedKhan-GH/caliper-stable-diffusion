// Draw half of word_attribution_layers@1: renders the 2.6x2.6x0.036 base plinth
// carrying the crisp 512x512 x0_full clean-image decode (blending 50% bicubic Jet
// DAAM overlay when a word is focused or hovered), 4 bronze corner drop-guides,
// 7 translucent stacked DAAM word planes (bottom-to-top painter order), framed
// borders, and a depth-writing pick pass for frontmost plane selection.

const WORD_COUNT: u32 = 7u;
const MAP_SIDE: u32 = 64u;
const MAP_CELLS: u32 = 4096u;
const DAAM_VALUE_COUNT: u32 = 28672u;

const PLANE_SIZE: f32 = 2.6;
const HALF_SIZE: f32 = 1.3;
const PLINTH_H: f32 = 0.036;
const STACK_BASE_Y: f32 = 0.42;
const STACK_STEP_Y: f32 = 0.33;
const FOCUS_LIFT_SELF: f32 = 0.14;
const FOCUS_LIFT_ABOVE: f32 = 0.09;
const EDGE_DEPTH_BIAS: f32 = 0.00035;
const GUIDE_DEPTH_BIAS: f32 = 0.00025;

// Palette matching site/attribution-view.js.
const COL_FILL_TOP: vec3<f32> = vec3<f32>(0.09411765, 0.09019608, 0.08235294);     // #181715
const COL_FILL_SIDE_A: vec3<f32> = vec3<f32>(0.08235294, 0.07843137, 0.07058824);  // #151412
const COL_FILL_SIDE_B: vec3<f32> = vec3<f32>(0.07058824, 0.06666667, 0.05882353);  // #12110f
const COL_EDGE: vec3<f32> = vec3<f32>(0.23921569, 0.23529412, 0.22352941);         // #3d3c39
const COL_LAYER_EDGE: vec3<f32> = vec3<f32>(0.33725490, 0.32549020, 0.30196078);   // #56534d
const COL_BASE_FRAME: vec3<f32> = vec3<f32>(0.47843137, 0.45882353, 0.41960784);   // #7a756b
const COL_BRONZE: vec3<f32> = vec3<f32>(0.70196078, 0.54509804, 0.34901961);       // #b38b59

struct PlinthOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) face_kind: u32,
}

struct LayerOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) word: u32,
}

struct LineOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

fn hidden_pos() -> vec4<f32> {
    return vec4<f32>(0.0, 0.0, 2.0, 1.0);
}

fn has_pinned_focus() -> bool {
    return params.focus_word >= -0.5;
}

fn focus_strength() -> f32 {
    if (has_pinned_focus()) {
        return 1.0;
    }
    if (params.hovered_word >= 0 && params.hovered_word < i32(WORD_COUNT)) {
        return 0.90;
    }
    return 0.0;
}

fn word_weight(w: u32) -> f32 {
    if (has_pinned_focus()) {
        let fc = clamp(params.focus_word, 0.0, 6.0);
        return clamp(1.0 - abs(f32(w) - fc), 0.0, 1.0);
    }
    if (params.hovered_word == i32(w)) {
        return 1.0;
    }
    return 0.0;
}

fn layer_y(w: u32) -> f32 {
    let slot = (WORD_COUNT - 1u) - w;
    var y = STACK_BASE_Y + f32(slot) * STACK_STEP_Y;
    let fs = focus_strength();
    if (fs > 0.001) {
        for (var k: u32 = 0u; k < WORD_COUNT; k = k + 1u) {
            let wk = word_weight(k);
            if (wk > 0.001) {
                let k_slot = (WORD_COUNT - 1u) - k;
                if (slot == k_slot) {
                    y = y + FOCUS_LIFT_SELF * wk * fs;
                } else if (slot > k_slot) {
                    y = y + FOCUS_LIFT_ABOVE * wk * fs;
                }
            }
        }
    }
    return y;
}

// Keys bicubic interpolation (a = -0.75, matching PyTorch align_corners=False) and Matplotlib Jet.
fn cubic_inner(d: f32) -> f32 {
    return (1.25 * d - 2.25) * d * d + 1.0;
}

fn cubic_outer(d: f32) -> f32 {
    return ((-0.75 * d + 3.75) * d - 6.0) * d + 3.0;
}

fn cubic_weights(f: f32) -> vec4<f32> {
    return vec4<f32>(
        cubic_outer(1.0 + f),
        cubic_inner(f),
        cubic_inner(1.0 - f),
        cubic_outer(2.0 - f),
    );
}

fn sample_heat(word: u32, uv: vec2<f32>) -> f32 {
    if (counts.daam_maps < DAAM_VALUE_COUNT || word >= WORD_COUNT) {
        return 0.0;
    }
    let g = uv * f32(MAP_SIDE) - vec2<f32>(0.5, 0.5);
    let b = vec2<i32>(floor(g));
    let f = g - vec2<f32>(b);
    let wx = cubic_weights(f.x);
    let wy = cubic_weights(f.y);
    let base = word * MAP_CELLS;

    var sum = 0.0;
    for (var j: i32 = 0; j < 4; j = j + 1) {
        let py = u32(clamp(b.y + j - 1, 0, 63));
        let row_off = base + py * MAP_SIDE;
        let x0 = u32(clamp(b.x - 1, 0, 63));
        let x1 = u32(clamp(b.x, 0, 63));
        let x2 = u32(clamp(b.x + 1, 0, 63));
        let x3 = u32(clamp(b.x + 2, 0, 63));
        let row = wx.x * daam_maps[row_off + x0]
            + wx.y * daam_maps[row_off + x1]
            + wx.z * daam_maps[row_off + x2]
            + wx.w * daam_maps[row_off + x3];
        sum = sum + wy[j] * row;
    }
    return clamp(sum, 0.0, 1.0);
}

fn jet_rgb(x: f32) -> vec3<f32> {
    let t = clamp(x, 0.0, 1.0);
    let r = clamp(min((t - 0.35) / 0.31, 1.0 - 0.5 * max(0.0, (t - 0.89) / 0.11)), 0.0, 1.0);
    let g = clamp(min((t - 0.125) / 0.25, (0.91 - t) / 0.27), 0.0, 1.0);
    let b = clamp(min(0.5 + 0.5 * (t / 0.11), (0.65 - t) / 0.31), 0.0, 1.0);
    return vec3<f32>(r, g, b);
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

fn plane_corner(k: u32, y: f32) -> vec3<f32> {
    var pts = array<vec2<f32>, 4>(
        vec2<f32>(-HALF_SIZE, -HALF_SIZE),
        vec2<f32>( HALF_SIZE, -HALF_SIZE),
        vec2<f32>( HALF_SIZE,  HALF_SIZE),
        vec2<f32>(-HALF_SIZE,  HALF_SIZE),
    );
    let p = pts[k & 3u];
    return vec3<f32>(p.x, y, p.y);
}

// ---- Pass 0: Opaque 2.6 x 2.6 x 0.036 base plinth with crisp 512x512 x0 image ----

@vertex
fn plinth_vs(@builtin(vertex_index) v: u32) -> PlinthOut {
    var out: PlinthOut;
    let face = v / 6u;
    let uv = quad_uv(v % 6u);
    let u = uv.x * 2.0 - 1.0;
    let w = uv.y * 2.0 - 1.0;
    let hh = PLINTH_H * 0.5;
    let cy = -hh;

    var local = vec3<f32>(0.0, 0.0, 0.0);
    if (face == 0u) {
        // Top (+Y): u -> +X, w -> +Z (row 0 at -Z, row 511 at +Z).
        local = vec3<f32>(u * HALF_SIZE, hh, w * HALF_SIZE);
        out.face_kind = 0u;
    } else if (face == 1u) {
        local = vec3<f32>(u * HALF_SIZE, -hh, -w * HALF_SIZE);
        out.face_kind = 2u;
    } else if (face == 2u) {
        local = vec3<f32>(u * HALF_SIZE, w * hh, HALF_SIZE);
        out.face_kind = 1u;
    } else if (face == 3u) {
        local = vec3<f32>(-u * HALF_SIZE, w * hh, -HALF_SIZE);
        out.face_kind = 2u;
    } else if (face == 4u) {
        local = vec3<f32>(HALF_SIZE, w * hh, -u * HALF_SIZE);
        out.face_kind = 2u;
    } else {
        local = vec3<f32>(-HALF_SIZE, w * hh, u * HALF_SIZE);
        out.face_kind = 1u;
    }

    out.uv = uv;
    out.position = camera::clip(vec3<f32>(local.x, cy + local.y, local.z));
    return out;
}

@fragment
fn plinth_fs(in: PlinthOut) -> @location(0) vec4<f32> {
    let tex_col = textureSample(base_image, caliper_linear, in.uv);
    let tex_dim = textureDimensions(base_image);
    var rgb = COL_FILL_SIDE_B;
    if (in.face_kind == 1u) {
        rgb = COL_FILL_SIDE_A;
    } else if (in.face_kind == 0u) {
        let has_img = tex_dim.x > 0u && tex_dim.y > 0u && counts.base_image >= tex_dim.x * tex_dim.y;
        rgb = select(COL_FILL_TOP, tex_col.rgb, has_img);
        let fs = focus_strength();
        if (fs > 0.001 && counts.daam_maps >= DAAM_VALUE_COUNT) {
            var over_rgb = vec3<f32>(0.0, 0.0, 0.0);
            var w_sum = 0.0;
            for (var w: u32 = 0u; w < WORD_COUNT; w = w + 1u) {
                let wk = word_weight(w);
                if (wk > 0.001) {
                    over_rgb = over_rgb + wk * jet_rgb(sample_heat(w, in.uv));
                    w_sum = w_sum + wk;
                }
            }
            if (w_sum > 0.001) {
                rgb = mix(rgb, over_rgb / w_sum, 0.50 * fs * clamp(w_sum, 0.0, 1.0));
            }
        }
    }
    return vec4<f32>(rgb, 1.0);
}

// ---- Pass 1: Plinth rim edges ----

@vertex
fn plinth_edge_vs(@builtin(vertex_index) v: u32) -> LineOut {
    var out: LineOut;
    let e = v / 6u;
    let dpr = max(caliper_view.time.z, 1.0);
    let fs = focus_strength();
    let y_top = 0.001;
    let y_bot = -PLINTH_H;

    var p0 = vec3<f32>(0.0);
    var p1 = vec3<f32>(0.0);
    var width_px = 1.0 * dpr;

    if (e < 4u) {
        p0 = plane_corner(e, y_top);
        p1 = plane_corner(e + 1u, y_top);
        out.color = vec4<f32>(mix(COL_BASE_FRAME, COL_BRONZE, fs), 1.0);
        width_px = 1.45 * dpr;
    } else if (e < 8u) {
        let k = e - 4u;
        p0 = plane_corner(k, y_bot);
        p1 = plane_corner(k + 1u, y_bot);
        out.color = vec4<f32>(COL_EDGE, 0.85);
    } else {
        let k = e - 8u;
        p0 = plane_corner(k, y_top);
        p1 = plane_corner(k, y_bot);
        out.color = vec4<f32>(COL_EDGE, 0.90);
    }

    var ca = camera::clip(p0);
    var cb = camera::clip(p1);
    ca.z = ca.z - EDGE_DEPTH_BIAS * ca.w;
    cb.z = cb.z - EDGE_DEPTH_BIAS * cb.w;
    out.position = segment_quad(ca, cb, v % 6u, width_px);
    return out;
}

// ---- Pass 2: 4 vertical bronze corner drop-guide lines from focused word plane(s) ----

@vertex
fn drop_guide_vs(@builtin(instance_index) w: u32, @builtin(vertex_index) v: u32) -> LineOut {
    var out: LineOut;
    out.color = vec4<f32>(COL_BRONZE, 0.0);
    if (w >= WORD_COUNT) {
        out.position = hidden_pos();
        return out;
    }
    let wf = word_weight(w) * focus_strength();
    if (wf <= 0.01) {
        out.position = hidden_pos();
        return out;
    }

    let c = v / 6u;
    let y_top = layer_y(w);
    let p0 = plane_corner(c, y_top);
    let p1 = plane_corner(c, 0.002);
    let dpr = max(caliper_view.time.z, 1.0);

    var ca = camera::clip(p0);
    var cb = camera::clip(p1);
    ca.z = ca.z - GUIDE_DEPTH_BIAS * ca.w;
    cb.z = cb.z - GUIDE_DEPTH_BIAS * cb.w;
    out.color = vec4<f32>(COL_BRONZE, 0.26 * wf);
    out.position = segment_quad(ca, cb, v % 6u, 1.2 * dpr);
    return out;
}

// ---- Pass 3: 7 translucent stacked DAAM word planes (bottom-to-top painter order) ----

@vertex
fn layer_vs(@builtin(instance_index) slot: u32, @builtin(vertex_index) v: u32) -> LayerOut {
    var out: LayerOut;
    if (slot >= WORD_COUNT) {
        out.position = hidden_pos();
        out.uv = vec2<f32>(0.0, 0.0);
        out.word = 0u;
        return out;
    }
    let w = (WORD_COUNT - 1u) - slot;
    let uv = quad_uv(v);
    let u = uv.x * 2.0 - 1.0;
    let z = uv.y * 2.0 - 1.0;
    let y = layer_y(w);

    out.uv = uv;
    out.word = w;
    out.position = camera::clip(vec3<f32>(u * HALF_SIZE, y, z * HALF_SIZE));
    return out;
}

@fragment
fn layer_fs(in: LayerOut) -> @location(0) vec4<f32> {
    let h = sample_heat(in.word, in.uv);
    let heat_col = jet_rgb(h);
    let fs = focus_strength();
    let sel = word_weight(in.word);

    let a_stack = smoothstep(0.13, 0.36, h) * mix(0.28, 0.62, smoothstep(0.32, 0.85, h));
    let a_sel = smoothstep(0.06, 0.22, h) * mix(0.44, 0.88, smoothstep(0.18, 0.72, h));
    let heat_a = mix(a_stack, a_sel, sel) * mix(1.0, mix(0.10, 1.0, sel), fs);
    let glass_a = 0.028 * mix(1.0, mix(0.30, 1.0, sel), fs);

    let out_a = glass_a * (1.0 - heat_a) + heat_a;
    let premul = COL_FILL_TOP * glass_a * (1.0 - heat_a) + heat_col * heat_a;
    let rgb = select(COL_FILL_TOP, premul / max(out_a, 1e-4), out_a > 1e-4);
    return vec4<f32>(rgb, out_a);
}

// ---- Pass 4: Word plane perimeter frames (bottom-to-top, bronze on focused/hovered) ----

@vertex
fn layer_edge_vs(@builtin(instance_index) slot: u32, @builtin(vertex_index) v: u32) -> LineOut {
    var out: LineOut;
    if (slot >= WORD_COUNT) {
        out.position = hidden_pos();
        out.color = vec4<f32>(0.0);
        return out;
    }
    let w = (WORD_COUNT - 1u) - slot;
    let fs = focus_strength();
    let sel = word_weight(w);
    let is_hov = params.hovered_word == i32(w);
    let is_pick_sel = pick::selected(w);

    var edge_rgb = mix(COL_LAYER_EDGE, mix(COL_EDGE, COL_BRONZE, sel), fs);
    var edge_a = mix(0.84, mix(0.26, 1.0, sel), fs);
    var width_px = mix(1.1, mix(1.0, 1.8, sel), fs);

    if (is_hov || is_pick_sel) {
        edge_rgb = COL_BRONZE;
        edge_a = max(edge_a, 0.92);
        width_px = max(width_px, 1.8);
    }

    let e = v / 6u;
    let y = layer_y(w);
    let p0 = plane_corner(e, y);
    let p1 = plane_corner(e + 1u, y);
    let dpr = max(caliper_view.time.z, 1.0);

    var ca = camera::clip(p0);
    var cb = camera::clip(p1);
    let bias = select(EDGE_DEPTH_BIAS, EDGE_DEPTH_BIAS * 1.6, sel > 0.35 || is_hov);
    ca.z = ca.z - bias * ca.w;
    cb.z = cb.z - bias * cb.w;
    out.color = vec4<f32>(edge_rgb, edge_a);
    out.position = segment_quad(ca, cb, v % 6u, width_px * dpr);
    return out;
}

@fragment
fn line_fs(in: LineOut) -> @location(0) vec4<f32> {
    return in.color;
}

// ---- Pass 5: Depth-writing pick pass for frontmost word plane selection ----

@vertex
fn pick_vs(@builtin(instance_index) w: u32, @builtin(vertex_index) v: u32) -> LayerOut {
    var out: LayerOut;
    if (w >= WORD_COUNT) {
        out.position = hidden_pos();
        out.uv = vec2<f32>(0.0, 0.0);
        out.word = 0u;
        return out;
    }
    let uv = quad_uv(v);
    let u = uv.x * 2.0 - 1.0;
    let z = uv.y * 2.0 - 1.0;
    let y = layer_y(w);

    out.uv = uv;
    out.word = w;
    out.position = camera::clip(vec3<f32>(u * HALF_SIZE, y, z * HALF_SIZE));
    return out;
}

@fragment
fn pick_fs(in: LayerOut) -> CaliperPicked {
    var out: CaliperPicked;
    out.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.id = pick::id(in.word);
    return out;
}
