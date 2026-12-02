// Derive half of unet_slabs@1: copy packed 18-slab activation maps (468 x 64 = 29,952 f32)
// and per-slab statistics (18 x 6 f32) into published resources, and emit pick items 0..17.

const SLAB_VALUE_COUNT: u32 = 29952u;
const SLAB_COUNT: u32 = 18u;

@compute @workgroup_size(256, 1, 1)
fn copy_slabs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= SLAB_VALUE_COUNT) {
        return;
    }
    let total = shapes.slabs_packed.z * shapes.slabs_packed.w;
    if (idx < total && idx < arrayLength(&slabs_packed)) {
        slab_values[idx] = slabs_packed[idx];
    } else {
        slab_values[idx] = 0.0;
    }
}

@compute @workgroup_size(32, 1, 1)
fn copy_meta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= SLAB_COUNT) {
        return;
    }
    var item: SlabItem;
    item.index = i;
    slab_items[i] = item;

    let rows = shapes.slab_stats.z;
    let cols = shapes.slab_stats.w;
    var stat: SlabMeta;
    if (i < rows && cols >= 6u && i * cols + 5u < arrayLength(&slab_stats)) {
        let base = i * cols;
        stat.p1 = slab_stats[base + 0u];
        stat.p99 = slab_stats[base + 1u];
        stat.mean_val = slab_stats[base + 2u];
        stat.std_val = slab_stats[base + 3u];
        stat.max_val = slab_stats[base + 4u];
        stat.res = slab_stats[base + 5u];
    } else {
        stat.p1 = 0.0;
        stat.p99 = 1.0;
        stat.mean_val = 0.0;
        stat.std_val = 0.0;
        stat.max_val = 0.0;
        stat.res = 64.0;
    }
    slab_meta[i] = stat;
}
