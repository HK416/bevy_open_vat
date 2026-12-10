// --- Structures ---

struct OpenVatParams {
    min_pos: vec3<f32>,
    frame_count: u32,
    max_pos: vec3<f32>,
};

struct VatInstanceData {
    start_frame: u32,
    frame_count: u32,
    rate: f32,
    offset: f32,
    looping: u32,
};

// A fading mesh's slot: both poses and the outgoing pose's weight. Mirrors `blend.rs`.
@if(VAT_BLEND)
struct VatBlendInstance {
    current: VatInstanceData,
    outgoing: VatInstanceData,
    // When `frozen` is non-zero the outgoing pose is these two frames, mixed by `frozen_mix`.
    frozen_frame_a: u32,
    frozen_frame_b: u32,
    frozen_mix: f32,
    frozen: u32,
    // The outgoing pose's weight is `saturate(time * weight_rate + weight_offset)`.
    weight_rate: f32,
    weight_offset: f32,
};

// --- Bindings ---

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var vat_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> ext: OpenVatParams;
@if(VAT_BLEND)
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var<storage, read> blend_data: array<VatBlendInstance>;
@else
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var<storage, read> instance_data: array<VatInstanceData>;

// --- Utility Functions ---

@if(VAT_BLEND)
fn get_blend_data_safe(tag: u32) -> VatBlendInstance {
    let len = arrayLength(&blend_data);
    if len == 0u {
        return VatBlendInstance();
    }
    return blend_data[tag % len];
}
@else
fn get_vat_data_safe(tag: u32) -> VatInstanceData {
    let len = arrayLength(&instance_data);
    if len == 0u {
        return VatInstanceData(0u, 0u, 0.0, 0.0, 1u);
    }
    let safe_tag = tag % len;
    return instance_data[safe_tag];
}

// The texels to read for an instance at the given shader time, and how far to blend between them.
struct VatSample {
    column: i32,
    row_curr: i32,
    row_next: i32,
    blend: f32,
};

// OpenVAT clip ranges share their boundary frame with the neighbouring clip: frame `start` holds
// the previous clip's last pose, so a clip's own frames are `start + 1 ..= end`. Looping clips are
// authored so that `end` repeats their first pose, so a loop runs end -> start + 1 -> ... -> end.
fn vat_sample(data: VatInstanceData, time: f32, uv_vat: vec2<f32>) -> VatSample {
    let progress = time * data.rate + data.offset;
    let count = data.frame_count;
    var curr: u32;
    var next: u32;
    var blend: f32;
    if count == 0u {
        // No clip: show `start_frame` (frame 0 for the default data) without animating.
        curr = data.start_frame;
        next = curr;
        blend = 0.0;
    } else if data.looping != 0u {
        let local = fract(progress) * f32(count);
        let k = min(u32(local), count - 1u);
        // Pose 0 is the clip's first pose, stored at `end`.
        curr = select(data.start_frame + k, data.start_frame + count, k == 0u);
        next = data.start_frame + k + 1u;
        blend = fract(local);
    } else {
        // Play the clip's own frames once, then hold the last one (`end`).
        let local = saturate(progress) * f32(count - 1u);
        let k = min(u32(local), count - 1u);
        curr = data.start_frame + 1u + k;
        next = min(curr + 1u, data.start_frame + count);
        blend = local - f32(k);
    }

    // `uv_vat` points at this vertex's texel in frame 0; each frame is one row further down.
    let base = vec2<i32>(uv_vat * vec2<f32>(textureDimensions(vat_texture)));
    return VatSample(
        base.x,
        base.y + i32(curr % ext.frame_count),
        base.y + i32(next % ext.frame_count),
        blend,
    );
}

// Exact texel reads: no sampler, no filtering between neighboring vertices or frames.
fn vat_load(column: i32, row: i32) -> vec3<f32> {
    return textureLoad(vat_texture, vec2<i32>(column, row), 0).rgb;
}

// [Coordinate System Conversion]
// Blender (Z-up Right-handed) -> Bevy (Y-up Right-handed)
// Blender: Forward: -Y, Up: +Z, Right: +X
// Bevy:    Forward: -Z, Up: +Y, Right: +X
//
// Mapping Logic:
// Bevy.x = Blender.x
// Bevy.y = Blender.z
// Bevy.z = -Blender.y
fn blender_to_bevy(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(v.x, v.z, -v.y);
}

fn vat_position(s: VatSample, v_pos: vec3<f32>) -> vec3<f32> {
    let encoded = mix(vat_load(s.column, s.row_curr), vat_load(s.column, s.row_next), s.blend);
    let offset = ext.min_pos + encoded * (ext.max_pos - ext.min_pos);
    return v_pos + blender_to_bevy(offset);
}

// Only call this when the normal is used: it costs two more texture reads.
fn vat_normal(s: VatSample) -> vec3<f32> {
    // Normals are stored in the lower half of the texture.
    let half = i32(textureDimensions(vat_texture).y / 2u);
    let n_curr = vat_load(s.column, s.row_curr + half) * 2.0 - 1.0;
    let n_next = vat_load(s.column, s.row_next + half) * 2.0 - 1.0;
    return blender_to_bevy(normalize(mix(n_curr, n_next, s.blend)));
}

// --- Crossfade (`VAT_BLEND`) ---
// The vertex shaders call these under the names of the single-pose functions above.

// Both poses of a fading mesh, and the outgoing pose's weight.
@if(VAT_BLEND)
struct VatBlendSample {
    current: VatSample,
    outgoing: VatSample,
    weight: f32,
};

@if(VAT_BLEND)
fn vat_blend_sample(data: VatBlendInstance, time: f32, uv_vat: vec2<f32>) -> VatBlendSample {
    var outgoing: VatSample;
    if data.frozen != 0u {
        // A clip of no frames shows its `start_frame`, which addresses each frozen frame.
        let a = vat_sample(VatInstanceData(data.frozen_frame_a, 0u, 0.0, 0.0, 0u), time, uv_vat);
        let b = vat_sample(VatInstanceData(data.frozen_frame_b, 0u, 0.0, 0.0, 0u), time, uv_vat);
        outgoing = VatSample(a.column, a.row_curr, b.row_curr, data.frozen_mix);
    } else {
        outgoing = vat_sample(data.outgoing, time, uv_vat);
    }
    let weight = time * data.weight_rate + data.weight_offset;
    // Non-finite (all exponent bits set) counts as 0; a comparison may be optimized not to see NaN.
    let finite = (bitcast<u32>(weight) & 0x7f800000u) != 0x7f800000u;
    return VatBlendSample(
        vat_sample(data.current, time, uv_vat),
        outgoing,
        select(0.0, saturate(weight), finite),
    );
}

@if(VAT_BLEND)
fn vat_blend_position(s: VatBlendSample, v_pos: vec3<f32>) -> vec3<f32> {
    return mix(vat_position(s.current, v_pos), vat_position(s.outgoing, v_pos), s.weight);
}

// Mixes two normals into a unit normal. Opposite normals cancel out: use the heavier one instead
// of normalizing a zero vector.
@if(VAT_BLEND)
fn vat_mix_normals(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    let mixed = mix(a, b, t);
    let len_sq = dot(mixed, mixed);
    return select(normalize(select(a, b, t > 0.5)), mixed * inverseSqrt(len_sq), len_sq > 1e-8);
}

// `vat_normal` for the outgoing pose. Unlike neighbouring frames of one clip, the two frames of a
// frozen pose can come from different clips and face opposite ways.
@if(VAT_BLEND)
fn vat_outgoing_normal(s: VatSample) -> vec3<f32> {
    let half = i32(textureDimensions(vat_texture).y / 2u);
    let n_curr = vat_load(s.column, s.row_curr + half) * 2.0 - 1.0;
    let n_next = vat_load(s.column, s.row_next + half) * 2.0 - 1.0;
    return blender_to_bevy(vat_mix_normals(n_curr, n_next, s.blend));
}

@if(VAT_BLEND)
fn vat_blend_normal(s: VatBlendSample) -> vec3<f32> {
    return vat_mix_normals(vat_normal(s.current), vat_outgoing_normal(s.outgoing), s.weight);
}
