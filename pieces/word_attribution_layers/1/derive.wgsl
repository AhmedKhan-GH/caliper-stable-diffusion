// Derive half of word_attribution_layers@1: copy per-word metadata (7 x 3 f32),
// min-max normalize 7 stacked 64x64 DAAM maps (28,672 f32) into [0, 1], emit pick
// items 0..6, and pack the 512x512 u8 clean-image x0_full decode into base_image.

const WORD_COUNT: u32 = 7u;
const MAP_CELLS: u32 = 4096u;
const DAAM_VALUE_COUNT: u32 = 28672u;
const COPY_X0_THREADS: u32 = 65536u;

@compute @workgroup_size(32, 1, 1)
fn copy_meta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= WORD_COUNT) {
        return;
    }

    var item: WordItem;
    item.index = i;
    word_items[i] = item;

    let rows = shapes.daam_ranges.z;
    let cols = shapes.daam_ranges.w;
    var entry: WordRange;
    if (i < rows && cols >= 3u && i * cols + 2u < arrayLength(&daam_ranges)) {
        let base = i * cols;
        entry.token_index = daam_ranges[base + 0u];
        entry.raw_min = daam_ranges[base + 1u];
        entry.raw_max = daam_ranges[base + 2u];
        entry.pad = 0.0;
    } else {
        entry.token_index = f32(i);
        entry.raw_min = 0.0;
        entry.raw_max = 1.0;
        entry.pad = 0.0;
    }
    daam_meta[i] = entry;
}

@compute @workgroup_size(256, 1, 1)
fn copy_daam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= DAAM_VALUE_COUNT) {
        return;
    }

    let total = shapes.daam_words.z * shapes.daam_words.w;
    if (idx >= total || idx >= arrayLength(&daam_words)) {
        daam_maps[idx] = 0.0;
        return;
    }

    let w = idx / MAP_CELLS;
    let rows = shapes.daam_ranges.z;
    let cols = shapes.daam_ranges.w;
    var raw_min = 0.0;
    var raw_max = 1.0;
    if (w < rows && cols >= 3u && w * cols + 2u < arrayLength(&daam_ranges)) {
        let base = w * cols;
        raw_min = daam_ranges[base + 1u];
        raw_max = daam_ranges[base + 2u];
    }

    let raw_val = daam_words[idx];
    let span = raw_max - raw_min;
    if (span <= 1e-8) {
        daam_maps[idx] = 0.0;
    } else {
        daam_maps[idx] = clamp((raw_val - raw_min) / span, 0.0, 1.0);
    }
}

@compute @workgroup_size(256, 1, 1)
fn copy_pixels(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = shapes.x0_full;
    var w = 0u;
    var h = 0u;
    var ch = 0u;
    if ((s.w == 3u || s.w == 4u) && s.z > 0u && s.y > 0u && s.z <= 512u && s.y <= 512u) {
        w = s.z;
        h = s.y;
        ch = s.w;
    }

    let total = w * h;
    if (gid.x == 0u) {
        base_image_size = vec2<u32>(w, h);
    }

    for (var i = gid.x; i < total; i = i + COPY_X0_THREADS) {
        let b = i * ch;
        let r = x0_full_at(b);
        let g = x0_full_at(b + 1u);
        let bl = x0_full_at(b + 2u);
        base_image[i] = r | (g << 8u) | (bl << 16u) | 0xff000000u;
    }
}
