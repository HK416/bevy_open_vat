use bevy::{
    asset::asset_changed::AssetChanged,
    camera::{
        primitives::{Aabb, MeshAabb},
        visibility::NoAutoAabb,
    },
    ecs::{
        entity::{EntityHashMap, EntityHashSet},
        relationship::RelationshipTarget,
    },
    mesh::MeshTag,
    pbr::ExtendedMaterial,
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::storage::ShaderBuffer,
};

#[cfg(feature = "blending")]
use crate::data::{VatBlendData, VatSourceMaterial};
use crate::{
    asset::{RemapInfo, VatAnimationClip},
    data::{
        VatAnimatedMeshes, VatAnimator, VatAnimatorOf, VatClipFinished, VatInstanceData,
        VatMaterialReady,
    },
    material::{OpenVatExtension, VatStandardMaterial},
};

/// Links meshes to the `VatAnimator` that drives them.
///
/// A new `StandardMaterial` mesh is linked to its nearest ancestor animator, and a new animator
/// is linked to the `StandardMaterial` meshes below it. Either side may arrive first: a glTF
/// scene spawns its meshes a few frames after the root, and an animator may be added to an
/// existing hierarchy. Meshes only ever get a `VatAnimatorOf` link, never a copy of the animator.
pub fn link_vat_meshes(
    mut commands: Commands,
    new_meshes: Query<
        Entity,
        (
            Added<MeshMaterial3d<StandardMaterial>>,
            Without<VatAnimator>,
        ),
    >,
    new_animators: Query<Entity, Added<VatAnimator>>,
    parents: Query<&ChildOf>,
    children: Query<&Children>,
    animators: Query<(), With<VatAnimator>>,
    std_meshes: Query<(), (With<MeshMaterial3d<StandardMaterial>>, Without<VatAnimator>)>,
) {
    let nearest_animator = |mesh: Entity| {
        parents
            .iter_ancestors(mesh)
            .find(|ancestor| animators.contains(*ancestor))
    };
    for mesh in &new_meshes {
        if let Some(source) = nearest_animator(mesh) {
            commands.entity(mesh).insert(VatAnimatorOf(source));
        }
    }
    for source in &new_animators {
        for mesh in children.iter_descendants(source) {
            // Skip meshes driven by a nested animator closer to them.
            if std_meshes.contains(mesh) && nearest_animator(mesh) == Some(source) {
                commands.entity(mesh).insert(VatAnimatorOf(source));
            }
        }
    }
}

type MaterialKey = (
    AssetId<StandardMaterial>,
    AssetId<Image>,
    AssetId<RemapInfo>,
    // Whether the material is compiled with blending.
    bool,
);

/// Converts the `StandardMaterial` of meshes driven by a `VatAnimator` (their own, or the one
/// they are linked to with `VatAnimatorOf`) into a VAT material.
///
/// One VAT material is shared per (material, texture, remap, blending) combination; the cache holds only
/// asset IDs, so a material no entity uses anymore is dropped and recreated on demand.
pub fn auto_setup_vat_materials(
    mut commands: Commands,
    query: Query<
        (
            Entity,
            Option<&VatAnimator>,
            Option<&VatAnimatorOf>,
            &MeshMaterial3d<StandardMaterial>,
        ),
        Or<(With<VatAnimator>, With<VatAnimatorOf>)>,
    >,
    sources: Query<&VatAnimator>,
    remap_infos: Res<Assets<RemapInfo>>,
    std_materials: Res<Assets<StandardMaterial>>,
    mut vat_materials: ResMut<Assets<VatStandardMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut material_cache: Local<HashMap<MaterialKey, AssetId<VatStandardMaterial>>>,
) {
    for (entity, own, link, mat_handle) in &query {
        let Some(animator) = own.or_else(|| link.and_then(|link| sources.get(link.0).ok())) else {
            continue;
        };
        let Some(remap) = remap_infos.get(&animator.remap_info) else {
            continue;
        };
        let os_remap = &remap.os_remap;

        let blending = animator.uses_blend_shader();
        let cache_key = (
            mat_handle.0.id(),
            animator.vat_texture.id(),
            animator.remap_info.id(),
            blending,
        );
        let cached = material_cache
            .get(&cache_key)
            .and_then(|id| vat_materials.get_strong_handle(*id));
        let extended_mat = match cached {
            Some(mat) => mat,
            None => {
                // Wait for the material to load; a glTF material usually arrives after the
                // small remap JSON, and converting a missing material would bake the default
                // white material into the cache.
                let Some(base_mat) = std_materials.get(&mat_handle.0).cloned() else {
                    continue;
                };

                let buffer = buffers.add(ShaderBuffer::from(vec![VatInstanceData::default()]));
                let mat = vat_materials.add(ExtendedMaterial {
                    base: base_mat,
                    extension: OpenVatExtension {
                        vat_texture: animator.vat_texture.clone(),
                        min_pos: Vec3::from_array(os_remap.min),
                        max_pos: Vec3::from_array(os_remap.max),
                        frame_count: os_remap.frames,
                        instance: buffer,
                        #[cfg(feature = "blending")]
                        blend: buffers.add(ShaderBuffer::from(vec![VatBlendData::default()])),
                        #[cfg(feature = "blending")]
                        blending,
                    },
                });
                material_cache.insert(cache_key, mat.id());
                mat
            }
        };

        commands
            .entity(entity)
            .remove::<MeshMaterial3d<StandardMaterial>>()
            .insert((
                MeshMaterial3d(extended_mat),
                VatMaterialReady,
                MeshTag::new(0),
                // Kept so `sync_blend_materials` can convert the mesh again.
                #[cfg(feature = "blending")]
                VatSourceMaterial(mat_handle.0.clone()),
            ));
    }

    // Drop cache entries whose source assets are gone, or whose VAT material no entity holds.
    material_cache.retain(|(mat_id, _, remap_id, _), vat_id| {
        std_materials.contains(*mat_id)
            && remap_infos.contains(*remap_id)
            && vat_materials.contains(*vat_id)
    });
}

/// Writes the GPU instance data of every VAT mesh whose playback state changed.
///
/// Each mesh owns a stable slot (its `MeshTag`) in its material's instance buffer, handed out
/// by a per-material free list so despawning one mesh never moves the others. Only dirty slots
/// are rewritten: a mesh is dirty when its material or link changed, its animator (own or
/// linked) changed or went away, its clip (re)loaded, or the shader clock wrapped.
pub fn update_instance_data(
    mut meshes: Query<(
        Entity,
        &mut MeshTag,
        &MeshMaterial3d<VatStandardMaterial>,
        Option<&VatAnimator>,
        Option<&VatAnimatorOf>,
    )>,
    changed_meshes: Query<
        Entity,
        Or<(
            Changed<MeshMaterial3d<VatStandardMaterial>>,
            Changed<VatAnimatorOf>,
        )>,
    >,
    changed_sources: Query<(Entity, Option<&VatAnimatedMeshes>), Changed<VatAnimator>>,
    sources: Query<(Entity, &VatAnimator, Option<&VatAnimatedMeshes>)>,
    animated: Query<&VatAnimatedMeshes>,
    mut removed_meshes: RemovedComponents<MeshMaterial3d<VatStandardMaterial>>,
    mut removed_links: RemovedComponents<VatAnimatorOf>,
    mut removed_sources: RemovedComponents<VatAnimator>,
    mut clip_events: MessageReader<AssetEvent<VatAnimationClip>>,
    time: Res<Time>,
    mut last_wrap_base: Local<f64>,
    clips: Res<Assets<VatAnimationClip>>,
    materials: Res<Assets<VatStandardMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut slots: Local<VatSlots>,
) {
    let slots = &mut *slots;
    let mut dirty = EntityHashSet::default();
    // Slot writes grouped by material: (slot, data).
    let mut writes: HashMap<AssetId<VatStandardMaterial>, Vec<(u32, SlotData)>> = HashMap::new();

    // Gone meshes free their slot and leave it idle.
    let mut any_removed = false;
    for entity in removed_meshes.read() {
        any_removed = true;
        if let Some((mat_id, slot)) = slots.by_entity.remove(&entity) {
            if let Some(pool) = slots.by_material.get_mut(&mat_id) {
                pool.free(slot);
            }
            writes
                .entry(mat_id)
                .or_default()
                .push((slot, SlotData::default()));
        }
    }
    if any_removed {
        // Pools of materials that were dropped since the last removal go with them.
        slots
            .by_material
            .retain(|mat_id, _| materials.contains(*mat_id));
    }
    // A removed animator leaves its own mesh and its linked meshes idle. A despawned source
    // also drops the links on its meshes, which `removed_links` catches.
    for source in removed_sources.read() {
        dirty.insert(source);
        if let Ok(linked) = animated.get(source) {
            dirty.extend(linked.iter());
        }
    }
    dirty.extend(removed_links.read());

    // New or re-materialised meshes get a slot in their material's buffer.
    for entity in &changed_meshes {
        let Ok((_, mut tag, mat_handle, ..)) = meshes.get_mut(entity) else {
            continue;
        };
        let mat_id = mat_handle.0.id();
        let slot = match slots.by_entity.get(&entity).copied() {
            Some((old_mat, slot)) if old_mat == mat_id => slot,
            old => {
                if let Some((old_mat, slot)) = old {
                    if let Some(pool) = slots.by_material.get_mut(&old_mat) {
                        pool.free(slot);
                    }
                    writes
                        .entry(old_mat)
                        .or_default()
                        .push((slot, SlotData::default()));
                }
                let slot = slots.by_material.entry(mat_id).or_default().alloc();
                slots.by_entity.insert(entity, (mat_id, slot));
                slot
            }
        };
        if tag.value != slot {
            tag.value = slot;
        }
        dirty.insert(entity);
    }

    // A changed animator dirties its own mesh and every mesh linked to it.
    for (source, linked) in &changed_sources {
        dirty.insert(source);
        dirty.extend(linked.into_iter().flat_map(VatAnimatedMeshes::iter));
    }

    // A clip that (re)loaded dirties the sources playing it.
    let loaded: HashSet<_> = clip_events.read().filter_map(loaded_clip).collect();
    if !loaded.is_empty() {
        for (source, animator, linked) in &sources {
            if animator_clips(animator).any(|clip| loaded.contains(&clip.id())) {
                dirty.insert(source);
                dirty.extend(linked.into_iter().flat_map(VatAnimatedMeshes::iter));
            }
        }
    }

    // `globals.time` wraps; the CPU folds the wrap into every offset, so rewrite everything.
    let wrap_base = time.elapsed_secs_f64() - time.elapsed_secs_wrapped_f64();
    if wrap_base != *last_wrap_base {
        *last_wrap_base = wrap_base;
        dirty.extend(meshes.iter().map(|(entity, ..)| entity));
    }

    for entity in dirty {
        // Sources that are not meshes have nothing to write.
        let Ok((_, tag, mat_handle, own, link)) = meshes.get(entity) else {
            continue;
        };
        let animator = own.or_else(|| {
            link.and_then(|link| sources.get(link.0).ok().map(|(_, animator, _)| animator))
        });
        let data = animator
            .map(|animator| SlotData::new(animator, &clips, wrap_base))
            .unwrap_or_default();
        writes
            .entry(mat_handle.0.id())
            .or_default()
            .push((tag.value, data));
    }

    for (mat_id, entries) in writes {
        let Some(len) = slots.by_material.get(&mat_id).map(|pool| pool.len as usize) else {
            continue;
        };
        let Some(mat) = materials.get(mat_id) else {
            continue;
        };
        write_slots(
            &mut buffers,
            &mat.extension.instance,
            len,
            entries.iter().map(|(slot, data)| (*slot, data.instance)),
        );
        // The blend buffer is indexed like the instance buffer, but only read by the blend shader.
        #[cfg(feature = "blending")]
        if mat.extension.blending {
            write_slots(
                &mut buffers,
                &mat.extension.blend,
                len,
                entries.iter().map(|(slot, data)| (*slot, data.blend)),
            );
        }
    }
}

/// The instance data and, if enabled, the data required for blending.
#[derive(Clone, Copy, Default)]
struct SlotData {
    instance: VatInstanceData,
    #[cfg(feature = "blending")]
    blend: VatBlendData,
}

impl SlotData {
    fn new(animator: &VatAnimator, clips: &Assets<VatAnimationClip>, wrap_base: f64) -> Self {
        Self {
            instance: clips
                .get(animator.current_clip())
                .map(|clip| animator.instance_data(clip, wrap_base))
                .unwrap_or_default(),
            #[cfg(feature = "blending")]
            blend: animator.blend_data(
                animator.blend_clip().and_then(|clip| clips.get(clip)),
                wrap_base,
            ),
        }
    }
}

/// The clips an animator plays: its primary clip and, with blending, its blend clip.
fn animator_clips(animator: &VatAnimator) -> impl Iterator<Item = &Handle<VatAnimationClip>> {
    let clips = std::iter::once(animator.current_clip());
    #[cfg(feature = "blending")]
    let clips = clips.chain(animator.blend_clip());

    clips
}

/// Writes `entries` into the slot buffer `handle`, growing it (by powers of two) to hold at
/// least `len` slots.
fn write_slots<T: bytemuck::Pod + Default>(
    buffers: &mut Assets<ShaderBuffer>,
    handle: &Handle<ShaderBuffer>,
    len: usize,
    entries: impl Iterator<Item = (u32, T)>,
) {
    // Bevy re-uploads a buffer whose asset changed. We just write if the buffer is already
    // large enough, otherwise we reallocate to the next power of 2.
    let Some(mut buffer) = buffers.get_mut(handle) else {
        return;
    };
    let have = buffer.cast_slice::<T>().map_or(0, <[_]>::len);
    if have < len {
        // Buffers only grow, by powers of two, they never shrink.
        let grow = len.next_power_of_two() - have;
        buffer.extend_from_slice(&vec![T::default(); grow]);
    }
    let Some(slice) = buffer.cast_slice_mut::<T>() else {
        return;
    };
    for (slot, data) in entries {
        slice[slot as usize] = data;
    }
}

/// The id of a clip that just became usable, if `event` says so.
fn loaded_clip(event: &AssetEvent<VatAnimationClip>) -> Option<AssetId<VatAnimationClip>> {
    match event {
        AssetEvent::Added { id }
        | AssetEvent::Modified { id }
        | AssetEvent::LoadedWithDependencies { id } => Some(*id),
        _ => None,
    }
}

/// Instance slots handed out per VAT material, kept across frames by `update_instance_data`.
#[derive(Default)]
pub struct VatSlots {
    by_material: HashMap<AssetId<VatStandardMaterial>, SlotPool>,
    by_entity: EntityHashMap<(AssetId<VatStandardMaterial>, u32)>,
}

/// Gives VAT meshes a bounding box that covers every animated pose.
///
/// Bevy computes the AABB from the rest pose, so frustum culling could drop meshes whose
/// animation moves vertices outside it. The rest bounds are grown by the VAT offset range,
/// and `NoAutoAabb` keeps Bevy from recomputing them.
pub fn update_vat_aabbs(
    mut commands: Commands,
    meshes: Res<Assets<Mesh>>,
    remap_infos: Res<Assets<RemapInfo>>,
    query: Query<
        (
            Entity,
            &Mesh3d,
            Option<&VatAnimator>,
            Option<&VatAnimatorOf>,
        ),
        (
            With<VatMaterialReady>,
            // `NoAutoAabb` stops Bevy from refreshing the bounds, so refresh them here when the
            // mesh is swapped or its asset changes.
            Or<(Without<NoAutoAabb>, Changed<Mesh3d>, AssetChanged<Mesh3d>)>,
        ),
    >,
    sources: Query<&VatAnimator>,
    mut warned_meshes: Local<HashSet<AssetId<Mesh>>>,
) {
    for (entity, mesh, own, link) in &query {
        let Some(animator) = own.or_else(|| link.and_then(|link| sources.get(link.0).ok())) else {
            continue;
        };
        let Some(mesh_asset) = meshes.get(mesh) else {
            continue;
        };
        // Once per mesh asset, not per entity or per frame: a crowd shares one mesh, and this
        // entity is revisited every frame until its remap loads.
        if !mesh_asset.contains_attribute(Mesh::ATTRIBUTE_UV_1) && warned_meshes.insert(mesh.id()) {
            warn!(
                "VAT mesh {:?} on {entity} has no UV1 (Mesh::ATTRIBUTE_UV_1); the VAT shader cannot compile without it",
                mesh.id()
            );
        }
        let Some(rest) = mesh_asset.get_aabb() else {
            continue;
        };
        let Some(remap) = remap_infos.get(&animator.remap_info) else {
            continue;
        };
        let (offset_min, offset_max) = remap.os_remap.offset_bounds();
        let aabb = Aabb::from_min_max(
            Vec3::from(rest.min()) + offset_min,
            Vec3::from(rest.max()) + offset_max,
        );
        commands.entity(entity).insert((aabb, NoAutoAabb));
    }
}

/// Triggers [`VatClipFinished`] once per playback run when a non-looping clip reaches its end
/// (its start when the speed is negative).
///
/// A run is the animator's run id (renewed by `play`, `seek` and insertion) plus the playback
/// direction. A run first seen is armed from its anchor, so one that starts at or past the end
/// never fires. A run seen before is checked against its anchor again, so a re-anchor (pause,
/// resume, `set_speed`) on the frame playback crosses the end still reports the finish; a
/// reported run stays finished however often the animator changes afterwards. A replaced run's
/// pending finish is dropped.
///
/// Finish times are only recomputed for animators that changed (or when clips load),
/// so idle frames just check the pending deadlines.
pub fn track_clip_finish(
    mut commands: Commands,
    time: Res<Time>,
    clips: Res<Assets<VatAnimationClip>>,
    all: Query<(Entity, &VatAnimator)>,
    changed: Query<(Entity, &VatAnimator), Changed<VatAnimator>>,
    mut removed: RemovedComponents<VatAnimator>,
    mut clip_events: MessageReader<AssetEvent<VatAnimationClip>>,
    mut pending: Local<EntityHashMap<(f64, Handle<VatAnimationClip>)>>,
    // (run id, forward, finished) of the run each animator was last seen in.
    mut runs: Local<EntityHashMap<(u64, bool, bool)>>,
) {
    for entity in removed.read() {
        pending.remove(&entity);
        runs.remove(&entity);
    }

    let mut schedule = |(entity, animator): (Entity, &VatAnimator)| {
        pending.remove(&entity);
        let handle = animator.current_clip();
        let Some(clip) = clips.get(handle).filter(|clip| !clip.looping) else {
            return;
        };
        let (run, forward) = (animator.run, animator.speed() > 0.0);
        let mut last = runs.get(&entity).copied();
        // Re-anchored past the end before the deadline was checked, possibly turning around.
        if let Some((last_run, last_forward, false)) = last
            && last_run == run
            && animator.anchored_at_end(clip, last_forward)
        {
            commands.trigger(VatClipFinished {
                entity,
                clip: handle.clone(),
            });
            last = Some((last_run, last_forward, true));
        }
        let finished = match last {
            Some((r, f, finished)) if (r, f) == (run, forward) => finished,
            _ => animator.anchored_at_end(clip, forward),
        };
        runs.insert(entity, (run, forward, finished));
        if !finished && let Some(at) = animator.finish_time(clip) {
            pending.insert(entity, (at, handle.clone()));
        }
    };
    changed.iter().for_each(&mut schedule);
    let loaded: HashSet<_> = clip_events.read().filter_map(loaded_clip).collect();
    if !loaded.is_empty() {
        all.iter()
            .filter(|(_, animator)| loaded.contains(&animator.current_clip().id()))
            .for_each(&mut schedule);
    }

    let now = time.elapsed_secs_f64();
    pending.retain(|&entity, (at, clip)| {
        if *at > now {
            return true;
        }
        commands.trigger(VatClipFinished {
            entity,
            clip: clip.clone(),
        });
        if let Some((.., finished)) = runs.get_mut(&entity) {
            *finished = true;
        }
        false
    });
}

/// Moves meshes to the other variant of their VAT material when their animator's
/// [`blending`](VatAnimator::set_blending) setting changes.
///
/// The `StandardMaterial` is a, so `auto_setup_vat_materials` converts it again
/// with the new setting and `update_instance_data` moves it to a slot in the new material.
#[cfg(feature = "blending")]
pub fn sync_blend_materials(
    mut commands: Commands,
    changed_sources: Query<
        (Entity, &VatAnimator, Option<&VatAnimatedMeshes>),
        Changed<VatAnimator>,
    >,
    meshes: Query<(&MeshMaterial3d<VatStandardMaterial>, &VatSourceMaterial)>,
    materials: Res<Assets<VatStandardMaterial>>,
) {
    for (source, animator, linked) in &changed_sources {
        let wanted = animator.uses_blend_shader();
        let targets =
            std::iter::once(source).chain(linked.into_iter().flat_map(VatAnimatedMeshes::iter));
        for mesh in targets {
            let Ok((material, std_material)) = meshes.get(mesh) else {
                continue;
            };
            let Some(material) = materials.get(&material.0) else {
                continue;
            };
            if material.extension.blending != wanted {
                commands
                    .entity(mesh)
                    .remove::<(MeshMaterial3d<VatStandardMaterial>, VatMaterialReady)>()
                    .insert(MeshMaterial3d(std_material.0.clone()));
            }
        }
    }
}

/// Finishes blend fades: at weight 1 the blend layer becomes the primary layer, at weight 0
/// the blend is dropped.
///
/// Like `track_clip_finish`, deadlines are only recomputed for animators that changed.
#[cfg(feature = "blending")]
pub fn settle_blends(
    time: Res<Time>,
    mut animators: ParamSet<(
        Query<(Entity, &VatAnimator), Changed<VatAnimator>>,
        Query<&mut VatAnimator>,
    )>,
    mut removed: RemovedComponents<VatAnimator>,
    mut pending: Local<EntityHashMap<f64>>,
) {
    for entity in removed.read() {
        pending.remove(&entity);
    }
    for (entity, animator) in &animators.p0() {
        match animator.blend_end_time() {
            Some(at) => pending.insert(entity, at),
            None => pending.remove(&entity),
        };
    }

    let now = time.elapsed_secs_f64();
    let mut query = animators.p1();
    pending.retain(|&entity, at| {
        if *at > now {
            return true;
        }
        if let Ok(mut animator) = query.get_mut(entity) {
            animator.settle_blend(now);
        }
        false
    });
}

/// Free-list allocator for instance slots in one material's buffer.
#[derive(Default)]
struct SlotPool {
    free: Vec<u32>,
    len: u32,
}

impl SlotPool {
    fn alloc(&mut self) -> u32 {
        self.free.pop().unwrap_or_else(|| {
            self.len += 1;
            self.len - 1
        })
    }

    fn free(&mut self, slot: u32) {
        self.free.push(slot);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;
    use core::time::Duration;

    /// A render-less app running the plugin's systems. `Shader` and `ShaderBuffer` assets are
    /// normally registered by the render plugins the plugin's `build` relies on.
    pub(crate) fn test_app() -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Shader>()
            .init_asset::<Mesh>()
            .init_asset::<Image>()
            .init_asset::<StandardMaterial>()
            .init_asset::<ShaderBuffer>()
            .add_plugins(crate::plugin::OpenVatPlugin);
        app
    }

    pub(crate) fn remap_handle(app: &mut App) -> Handle<RemapInfo> {
        app.world_mut()
            .resource_mut::<Assets<RemapInfo>>()
            .add(RemapInfo {
                os_remap: crate::asset::OsRemap {
                    min: [-1.0; 3],
                    max: [1.0; 3],
                    frames: 4,
                },
                animations: default(),
            })
    }

    /// An animator over the test remap, a dummy texture and a loaded 2-second clip.
    fn animator(app: &mut App) -> VatAnimator {
        let remap = remap_handle(app);
        let image = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        let clip = app
            .world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .add(VatAnimationClip {
                start_frame: 0,
                end_frame: 20,
                frame_rate: 10.0,
                looping: true,
            });
        VatAnimator::new(remap, image, clip)
    }

    pub(crate) fn std_material(app: &mut App) -> Handle<StandardMaterial> {
        app.world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default())
    }

    fn spawn_std_mesh(app: &mut App, parent: Option<Entity>) -> Entity {
        let material = std_material(app);
        let mut entity = app.world_mut().spawn(MeshMaterial3d(material));
        if let Some(parent) = parent {
            entity.insert(ChildOf(parent));
        }
        entity.id()
    }

    fn has<C: Component>(app: &App, entity: Entity) -> bool {
        app.world().get::<C>(entity).is_some()
    }

    /// The GPU instance data at `mesh`'s slot in its material's buffer.
    fn instance_at(app: &App, mesh: Entity) -> VatInstanceData {
        let world = app.world();
        let material = world
            .get::<MeshMaterial3d<VatStandardMaterial>>(mesh)
            .expect("mesh has a VAT material");
        let tag = world
            .get::<MeshTag>(mesh)
            .expect("mesh has a MeshTag")
            .value;
        let buffer = world
            .resource::<Assets<VatStandardMaterial>>()
            .get(&material.0)
            .unwrap()
            .extension
            .instance
            .clone();
        world
            .resource::<Assets<ShaderBuffer>>()
            .get(&buffer)
            .unwrap()
            .cast_slice::<VatInstanceData>()
            .unwrap()[tag as usize]
    }

    fn assert_linked_to(app: &App, mesh: Entity, source: Entity) {
        assert_eq!(
            app.world().get::<VatAnimatorOf>(mesh).map(|l| l.0),
            Some(source),
            "mesh must point at its source animator"
        );
        assert!(has::<MeshMaterial3d<VatStandardMaterial>>(app, mesh));
        assert!(!has::<MeshMaterial3d<StandardMaterial>>(app, mesh));
        assert!(
            !has::<VatAnimator>(app, mesh),
            "mesh must not get a copy of the animator"
        );
    }

    #[test]
    fn test_scene_meshes_link_to_root_animator() {
        let mut app = test_app();
        let animator = animator(&mut app);
        let root = app.world_mut().spawn(animator).id();
        let container = app.world_mut().spawn(ChildOf(root)).id();
        let mesh = spawn_std_mesh(&mut app, Some(container));

        app.update();
        app.update();
        assert_linked_to(&app, mesh, root);
        assert!(!has::<VatAnimator>(&app, container));
    }

    #[test]
    fn test_mesh_added_later_is_linked() {
        let mut app = test_app();
        let animator = animator(&mut app);
        let root = app.world_mut().spawn(animator).id();
        // Some unrelated child first (a blob shadow, a collider...), then the mesh arrives
        // later, as a glTF scene does.
        app.world_mut().spawn(ChildOf(root));
        app.update();
        let mesh = spawn_std_mesh(&mut app, Some(root));

        app.update();
        app.update();
        assert_linked_to(&app, mesh, root);
    }

    #[test]
    fn test_animator_added_later_links_existing_meshes() {
        let mut app = test_app();
        let root = app.world_mut().spawn_empty().id();
        let mesh = spawn_std_mesh(&mut app, Some(root));
        app.update();
        assert!(has::<MeshMaterial3d<StandardMaterial>>(&app, mesh));

        let animator = animator(&mut app);
        app.world_mut().entity_mut(root).insert(animator);
        app.update();
        app.update();
        assert_linked_to(&app, mesh, root);
    }

    #[test]
    fn test_unrelated_mesh_is_untouched() {
        let mut app = test_app();
        let animator = animator(&mut app);
        let root = app.world_mut().spawn(animator).id();
        let material = std_material(&mut app);
        app.world_mut()
            .spawn((MeshMaterial3d(material.clone()), ChildOf(root)));
        let bystander = app.world_mut().spawn(MeshMaterial3d(material)).id();

        app.update();
        app.update();
        assert!(has::<MeshMaterial3d<StandardMaterial>>(&app, bystander));
        assert!(!has::<VatAnimatorOf>(&app, bystander));
    }

    #[test]
    fn test_source_change_reaches_linked_mesh() {
        let mut app = test_app();
        let animator = animator(&mut app);
        let root = app.world_mut().spawn(animator).id();
        let mesh = spawn_std_mesh(&mut app, Some(root));
        app.update();
        app.update();
        assert_linked_to(&app, mesh, root);

        let time = *app.world().resource::<Time>();
        app.world_mut()
            .get_mut::<VatAnimator>(root)
            .unwrap()
            .set_speed(2.0, &time);
        app.update();
        // 20 frames at 10 fps is a 2 s clip; rate is speed / duration.
        assert_eq!(instance_at(&app, mesh).rate, 1.0);
    }

    /// Spawns an entity that is both the animator and the mesh.
    fn spawn_vat(
        app: &mut App,
        animator: &VatAnimator,
        material: &Handle<StandardMaterial>,
    ) -> Entity {
        app.world_mut()
            .spawn((animator.clone(), MeshMaterial3d(material.clone())))
            .id()
    }

    fn tag_of(app: &App, entity: Entity) -> u32 {
        app.world().get::<MeshTag>(entity).unwrap().value
    }

    /// The whole instance buffer of `mesh`'s material.
    fn buffer_of(app: &App, mesh: Entity) -> Vec<VatInstanceData> {
        let world = app.world();
        let material = world
            .get::<MeshMaterial3d<VatStandardMaterial>>(mesh)
            .unwrap();
        let buffer = world
            .resource::<Assets<VatStandardMaterial>>()
            .get(&material.0)
            .unwrap()
            .extension
            .instance
            .clone();
        world
            .resource::<Assets<ShaderBuffer>>()
            .get(&buffer)
            .unwrap()
            .cast_slice::<VatInstanceData>()
            .unwrap()
            .to_vec()
    }

    #[test]
    fn test_slot_pool_reuses_freed_slots() {
        let mut p = SlotPool::default();
        assert_eq!((p.alloc(), p.alloc(), p.alloc()), (0, 1, 2));
        p.free(1);
        assert_eq!(p.alloc(), 1);
        assert_eq!(p.alloc(), 3);
        assert_eq!(p.len, 4);
    }

    #[test]
    fn test_slots_survive_despawn() {
        let mut app = test_app();
        let animator = animator(&mut app);
        let material = std_material(&mut app);
        let [a, b, c] = [(); 3].map(|_| spawn_vat(&mut app, &animator, &material));
        app.update();
        app.update();
        let mut tags = [a, b, c].map(|e| tag_of(&app, e));
        tags.sort();
        assert_eq!(tags, [0, 1, 2]);
        let (tag_a, tag_b, tag_c) = (tag_of(&app, a), tag_of(&app, b), tag_of(&app, c));

        app.world_mut().despawn(b);
        app.update();
        assert_eq!(
            (tag_of(&app, a), tag_of(&app, c)),
            (tag_a, tag_c),
            "slots must not shift"
        );
        assert_eq!(
            buffer_of(&app, a)[tag_b as usize],
            VatInstanceData::default()
        );

        let d = spawn_vat(&mut app, &animator, &material);
        app.update();
        app.update();
        assert_eq!(tag_of(&app, d), tag_b, "freed slot is reused");
    }

    #[test]
    fn test_only_changed_instance_is_rewritten() {
        let mut app = test_app();
        let animator = animator(&mut app);
        let material = std_material(&mut app);
        let a = spawn_vat(&mut app, &animator, &material);
        let b = spawn_vat(&mut app, &animator, &material);
        app.update();
        app.update();
        app.update();
        let (tag_a, tag_b) = (tag_of(&app, a), tag_of(&app, b));

        // Poison B's slot behind the plugin's back; a dirty-only writer leaves it alone.
        let sentinel = VatInstanceData {
            start_frame: 12345,
            ..default()
        };
        let buffer = app
            .world()
            .resource::<Assets<VatStandardMaterial>>()
            .get(
                &app.world()
                    .get::<MeshMaterial3d<VatStandardMaterial>>(a)
                    .unwrap()
                    .0,
            )
            .unwrap()
            .extension
            .instance
            .clone();
        app.world_mut()
            .resource_mut::<Assets<ShaderBuffer>>()
            .get_mut(&buffer)
            .unwrap()
            .cast_slice_mut::<VatInstanceData>()
            .unwrap()[tag_b as usize] = sentinel;

        let time = *app.world().resource::<Time>();
        app.world_mut()
            .get_mut::<VatAnimator>(a)
            .unwrap()
            .set_speed(2.0, &time);
        app.update();
        let after = buffer_of(&app, a);
        assert_eq!(after[tag_a as usize].rate, 1.0);
        assert_eq!(after[tag_b as usize], sentinel);
    }

    #[test]
    fn test_clip_load_updates_its_users() {
        let mut app = test_app();
        let mut animator_a = animator(&mut app);
        let material = std_material(&mut app);
        let pending = app
            .world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .reserve_handle();
        let animator_b = animator_a.clone();
        animator_a.play(pending.clone(), app.world().resource::<Time>());
        let a = spawn_vat(&mut app, &animator_a, &material);
        let b = spawn_vat(&mut app, &animator_b, &material);
        app.update();
        app.update();
        assert_eq!(instance_at(&app, a), VatInstanceData::default());
        assert_eq!(instance_at(&app, b).frame_count, 20);

        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .insert(
                &pending,
                VatAnimationClip {
                    start_frame: 5,
                    end_frame: 25,
                    frame_rate: 10.0,
                    looping: true,
                },
            )
            .unwrap();
        app.update();
        app.update();
        assert_eq!(instance_at(&app, a).start_frame, 5);
        assert_eq!(instance_at(&app, a).frame_count, 20);
    }

    #[test]
    fn test_idle_frame_does_not_touch_buffers() {
        #[derive(Resource, Default)]
        struct Touched(bool);
        let mut app = test_app();
        app.init_resource::<Touched>().add_systems(
            Last,
            |buffers: Res<Assets<ShaderBuffer>>, mut touched: ResMut<Touched>| {
                touched.0 = buffers.is_changed();
            },
        );
        let animator = animator(&mut app);
        let material = std_material(&mut app);
        spawn_vat(&mut app, &animator, &material);
        app.update();
        app.update();
        app.update();
        assert!(
            !app.world().resource::<Touched>().0,
            "idle frame must not write"
        );
    }

    #[test]
    fn test_replacing_standard_material_rebuilds_vat_material() {
        let mut app = test_app();
        let animator = animator(&mut app);
        let material = std_material(&mut app);
        let entity = spawn_vat(&mut app, &animator, &material);
        app.update();
        app.update();
        let first = app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(entity)
            .unwrap()
            .0
            .clone();

        // Swapping the source material (as the README suggests) must rebuild the VAT one.
        let replacement = std_material(&mut app);
        app.world_mut()
            .entity_mut(entity)
            .insert(MeshMaterial3d(replacement));
        app.update();
        app.update();
        assert!(!has::<MeshMaterial3d<StandardMaterial>>(&app, entity));
        let second = &app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(entity)
            .unwrap()
            .0;
        assert_ne!(*second, first, "a new VAT material must be built");
    }

    #[test]
    fn test_waits_for_standard_material() {
        let mut app = test_app();
        let remap = remap_handle(&mut app);
        let image = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        let pending = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .reserve_handle();
        let entity = app
            .world_mut()
            .spawn((
                VatAnimator::new(remap, image, Handle::default()),
                MeshMaterial3d(pending.clone()),
            ))
            .id();

        app.update();
        assert!(
            app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(entity)
                .is_some(),
            "must keep the original material until it is loaded"
        );
        assert!(
            app.world()
                .get::<MeshMaterial3d<VatStandardMaterial>>(entity)
                .is_none()
        );

        let red = Color::srgb(1.0, 0.0, 0.0);
        app.world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .insert(
                &pending,
                StandardMaterial {
                    base_color: red,
                    ..default()
                },
            )
            .unwrap();
        app.update();
        let vat = app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(entity)
            .expect("converted once the material is loaded");
        let materials = app.world().resource::<Assets<VatStandardMaterial>>();
        assert_eq!(materials.get(&vat.0).unwrap().base.base_color, red);
    }

    /// The clip of every `VatClipFinished`, in trigger order.
    #[derive(Resource, Default)]
    struct Finished(Vec<Handle<VatAnimationClip>>);

    /// A test app whose clock starts at 0 s and advances 100 ms per update, recording every
    /// `VatClipFinished`.
    fn finish_app() -> App {
        let mut app = test_app();
        let step = Duration::from_millis(100);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(step))
            .init_resource::<Finished>()
            .add_observer(|finished: On<VatClipFinished>, mut log: ResMut<Finished>| {
                log.0.push(finished.clip.clone());
            });
        // The first update only starts the clock.
        app.update();
        app
    }

    /// A 1-second clip.
    fn clip_asset(app: &mut App, looping: bool) -> Handle<VatAnimationClip> {
        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .add(VatAnimationClip {
                start_frame: 0,
                end_frame: 10,
                frame_rate: 10.0,
                looping,
            })
    }

    fn spawn_playing(app: &mut App, clip: &Handle<VatAnimationClip>) -> Entity {
        app.world_mut()
            .spawn(VatAnimator::new(default(), default(), clip.clone()))
            .id()
    }

    /// Runs `frames` updates of 100 ms each.
    fn step(app: &mut App, frames: u32) {
        for _ in 0..frames {
            app.update();
        }
    }

    fn finished(app: &App) -> &[Handle<VatAnimationClip>] {
        &app.world().resource::<Finished>().0
    }

    /// Changes `entity`'s animator between frames, at the last frame's time.
    fn edit(app: &mut App, entity: Entity, change: impl FnOnce(&mut VatAnimator, &Time)) {
        let time = *app.world().resource::<Time>();
        change(
            &mut app.world_mut().get_mut::<VatAnimator>(entity).unwrap(),
            &time,
        );
    }

    /// Changes `entity`'s animator in `Update` on the frame at `ms`, before the tracker runs.
    fn edit_at(
        app: &mut App,
        entity: Entity,
        ms: u64,
        change: impl Fn(&mut VatAnimator, &Time) + Send + Sync + 'static,
    ) {
        app.add_systems(
            Update,
            move |time: Res<Time>, mut animators: Query<&mut VatAnimator>| {
                if time.elapsed() == Duration::from_millis(ms)
                    && let Ok(mut animator) = animators.get_mut(entity)
                {
                    change(&mut animator, &time);
                }
            },
        );
    }

    #[test]
    fn test_finish_survives_reanchoring_every_frame() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        spawn_playing(&mut app, &clip);
        app.add_systems(
            Update,
            |time: Res<Time>, mut animators: Query<&mut VatAnimator>| {
                for mut animator in &mut animators {
                    animator.set_speed(1.0, &time);
                }
            },
        );

        step(&mut app, 30);
        assert_eq!(finished(&app), [clip]);
    }

    #[test]
    fn test_finish_survives_pause_on_the_crossing_frame() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &clip);
        edit_at(&mut app, entity, 1000, |animator, time| {
            animator.pause(time)
        });

        step(&mut app, 10);
        assert_eq!(finished(&app).len(), 1);
        edit(&mut app, entity, VatAnimator::resume);
        step(&mut app, 10);
        assert_eq!(finished(&app), [clip]);
    }

    #[test]
    fn test_touching_a_finished_animator_does_not_finish_again() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &clip);
        step(&mut app, 12);
        assert_eq!(finished(&app).len(), 1);

        for _ in 0..5 {
            app.world_mut()
                .get_mut::<VatAnimator>(entity)
                .unwrap()
                .vat_texture = Handle::default();
            app.update();
        }
        edit(&mut app, entity, VatAnimator::pause);
        app.update();
        edit(&mut app, entity, VatAnimator::resume);
        app.update();
        edit(&mut app, entity, |animator, time| {
            animator.set_speed(2.0, time)
        });
        step(&mut app, 5);
        assert_eq!(finished(&app), [clip]);
    }

    #[test]
    fn test_seek_and_play_start_new_runs() {
        let mut app = finish_app();
        let first = clip_asset(&mut app, false);
        let second = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &first);
        step(&mut app, 12);
        assert_eq!(finished(&app).len(), 1);

        // At 1.2 s, half a second before the end.
        edit(&mut app, entity, |animator, time| animator.seek(0.5, time));
        step(&mut app, 4);
        assert_eq!(finished(&app).len(), 1, "not at the end yet");
        step(&mut app, 2);
        assert_eq!(finished(&app), [first.clone(), first.clone()]);

        let next = second.clone();
        edit(&mut app, entity, move |animator, time| {
            animator.play(next, time)
        });
        step(&mut app, 12);
        assert_eq!(finished(&app), [first.clone(), first, second]);
    }

    #[test]
    fn test_play_on_the_crossing_frame_drops_the_old_finish() {
        let mut app = finish_app();
        let first = clip_asset(&mut app, false);
        let second = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &first);
        let next = second.clone();
        edit_at(&mut app, entity, 1000, move |animator, time| {
            animator.play(next.clone(), time)
        });

        step(&mut app, 15);
        assert!(
            finished(&app).is_empty(),
            "the replaced run must not finish"
        );
        step(&mut app, 10);
        assert_eq!(
            app.world()
                .get::<VatAnimator>(entity)
                .unwrap()
                .current_clip(),
            &second
        );
        assert_eq!(finished(&app), [second]);
    }

    #[test]
    fn test_seek_on_the_crossing_frame_drops_the_old_finish() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &clip);
        edit_at(&mut app, entity, 1000, |animator, time| {
            animator.seek(0.0, time)
        });

        step(&mut app, 15);
        assert!(
            finished(&app).is_empty(),
            "the replaced run must not finish"
        );
        step(&mut app, 10);
        assert_eq!(finished(&app), [clip]);
    }

    #[test]
    fn test_starting_at_the_end_does_not_finish() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        for elapsed in [1.0, 5.0] {
            app.world_mut()
                .spawn(VatAnimator::new(default(), default(), clip.clone()).with_elapsed(elapsed));
        }
        let sought = spawn_playing(&mut app, &clip);
        step(&mut app, 5);
        edit(&mut app, sought, |animator, time| animator.seek(1.0, time));

        step(&mut app, 20);
        assert!(finished(&app).is_empty());
    }

    #[test]
    fn test_reversing_after_the_end_finishes_at_the_start() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &clip);
        step(&mut app, 12);
        assert_eq!(finished(&app).len(), 1);

        // Unclamped, playback is at 1.2 s, so it is back at the start at 2.4 s.
        edit(&mut app, entity, |animator, time| {
            animator.set_speed(-1.0, time)
        });
        step(&mut app, 10);
        assert_eq!(finished(&app).len(), 1, "not at the start yet");
        step(&mut app, 4);
        assert_eq!(finished(&app), [clip.clone(), clip.clone()]);

        edit(&mut app, entity, |animator, time| {
            animator.set_speed(-2.0, time)
        });
        step(&mut app, 5);
        assert_eq!(finished(&app), [clip.clone(), clip]);
    }

    #[test]
    fn test_reversing_on_the_crossing_frame_finishes_at_both_ends() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &clip);
        edit_at(&mut app, entity, 1000, |animator, time| {
            animator.set_speed(-1.0, time)
        });

        step(&mut app, 11);
        assert_eq!(finished(&app).len(), 1);
        step(&mut app, 10);
        assert_eq!(finished(&app), [clip.clone(), clip]);
    }

    #[test]
    fn test_paused_still_and_looping_animators_never_finish() {
        let mut app = finish_app();
        let once = clip_asset(&mut app, false);
        let looping = clip_asset(&mut app, true);
        let new =
            |clip: &Handle<VatAnimationClip>| VatAnimator::new(default(), default(), clip.clone());
        app.world_mut().spawn(new(&once).paused());
        app.world_mut().spawn(new(&once).with_speed(0.0));
        app.world_mut().spawn(new(&looping));
        app.world_mut().spawn(new(&looping).with_speed(-1.0));
        // Re-anchor every frame without changing direction or play state.
        app.add_systems(
            Update,
            |time: Res<Time>, mut animators: Query<&mut VatAnimator>| {
                for mut animator in &mut animators {
                    let speed = animator.speed();
                    animator.set_speed(speed, &time);
                }
            },
        );

        step(&mut app, 50);
        assert!(finished(&app).is_empty());
    }

    #[test]
    fn test_clip_loaded_later_is_tracked() {
        let mut app = finish_app();
        let clip = app
            .world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .reserve_handle();
        spawn_playing(&mut app, &clip);
        step(&mut app, 3);
        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .insert(
                &clip,
                VatAnimationClip {
                    start_frame: 0,
                    end_frame: 10,
                    frame_rate: 10.0,
                    looping: false,
                },
            )
            .unwrap();

        step(&mut app, 6);
        assert!(finished(&app).is_empty(), "not at the end yet");
        step(&mut app, 2);
        assert_eq!(finished(&app), [clip]);
    }

    #[test]
    fn test_removed_animator_does_not_finish() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &clip);
        step(&mut app, 5);
        app.world_mut().entity_mut(entity).remove::<VatAnimator>();

        step(&mut app, 10);
        assert!(finished(&app).is_empty());
    }

    #[test]
    fn test_reinserted_animator_starts_a_new_run() {
        let mut app = finish_app();
        let clip = clip_asset(&mut app, false);
        let entity = spawn_playing(&mut app, &clip);
        step(&mut app, 12);
        assert_eq!(finished(&app).len(), 1);

        // At 1.2 s, so the new run ends at 2.2 s.
        app.world_mut().entity_mut(entity).insert(VatAnimator::new(
            default(),
            default(),
            clip.clone(),
        ));
        step(&mut app, 9);
        assert_eq!(finished(&app).len(), 1, "not at the end yet");
        step(&mut app, 2);
        assert_eq!(finished(&app), [clip.clone(), clip]);
    }

    #[cfg(feature = "blending")]
    mod blending {
        use super::*;
        use bevy::time::TimeUpdateStrategy;
        use core::time::Duration;

        fn vat_material(app: &App, mesh: Entity) -> OpenVatExtension {
            let world = app.world();
            let material = world
                .get::<MeshMaterial3d<VatStandardMaterial>>(mesh)
                .expect("mesh has a VAT material");
            world
                .resource::<Assets<VatStandardMaterial>>()
                .get(&material.0)
                .unwrap()
                .extension
                .clone()
        }

        fn blend_buffer_of(app: &App, mesh: Entity) -> Vec<VatBlendData> {
            app.world()
                .resource::<Assets<ShaderBuffer>>()
                .get(&vat_material(app, mesh).blend)
                .unwrap()
                .cast_slice::<VatBlendData>()
                .unwrap()
                .to_vec()
        }

        fn add_clip(app: &mut App, start_frame: u32) -> Handle<VatAnimationClip> {
            app.world_mut()
                .resource_mut::<Assets<VatAnimationClip>>()
                .add(VatAnimationClip {
                    start_frame,
                    end_frame: start_frame + 2,
                    frame_rate: 10.0,
                    looping: true,
                })
        }

        #[test]
        fn test_toggling_blending_swaps_material_variant() {
            let mut app = test_app();
            let animator = animator(&mut app).with_blending();
            let root = app.world_mut().spawn(animator).id();
            let mesh = spawn_std_mesh(&mut app, Some(root));
            app.update();
            app.update();
            assert_linked_to(&app, mesh, root);
            assert!(vat_material(&app, mesh).blending);
            let blend_material = vat_material(&app, mesh);

            app.world_mut()
                .get_mut::<VatAnimator>(root)
                .unwrap()
                .set_blending(false);
            app.update();
            app.update();
            assert_linked_to(&app, mesh, root);
            let plain = vat_material(&app, mesh);
            assert!(!plain.blending);
            assert_ne!(plain.instance, blend_material.instance);
            // The new slot carries the animation; 20 frames at 10 fps is a 2 s clip.
            assert_eq!(instance_at(&app, mesh).rate, 0.5);

            // And back. No mesh held the blend variant meanwhile, so it was dropped and is
            // rebuilt, like any VAT material nothing uses.
            app.world_mut()
                .get_mut::<VatAnimator>(root)
                .unwrap()
                .set_blending(true);
            app.update();
            app.update();
            assert!(vat_material(&app, mesh).blending);
            assert_eq!(instance_at(&app, mesh).rate, 0.5);
        }

        #[test]
        fn test_blend_buffer_tracks_instance_buffer() {
            let mut app = test_app();
            let animator = animator(&mut app).with_blending();
            let material = std_material(&mut app);
            let meshes = [(); 3].map(|_| spawn_vat(&mut app, &animator, &material));
            app.update();
            app.update();
            assert_eq!(
                blend_buffer_of(&app, meshes[0]).len(),
                buffer_of(&app, meshes[0]).len()
            );
            assert!(buffer_of(&app, meshes[0]).len() >= 3);

            let other = add_clip(&mut app, 2);
            let time = *app.world().resource::<Time>();
            app.world_mut()
                .get_mut::<VatAnimator>(meshes[1])
                .unwrap()
                .set_blend(other, 0.0, 0.25, &time);
            app.update();
            let blends = blend_buffer_of(&app, meshes[1]);
            let blend = blends[tag_of(&app, meshes[1]) as usize];
            assert_eq!((blend.weight_rate, blend.weight_offset), (0.0, 0.25));
            assert_eq!(blend.layer.start_frame, 2);
            assert_eq!(
                blends[tag_of(&app, meshes[0]) as usize],
                VatBlendData::default(),
                "other instances are not blended"
            );

            // A despawned mesh leaves its blend slot idle too.
            let tag = tag_of(&app, meshes[1]);
            app.world_mut().despawn(meshes[1]);
            app.update();
            assert_eq!(
                blend_buffer_of(&app, meshes[0])[tag as usize],
                VatBlendData::default()
            );
        }

        #[test]
        fn test_crossfade_settles_in_app() {
            let mut app = test_app();
            app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                100,
            )));
            let animator = animator(&mut app).with_blending();
            let material = std_material(&mut app);
            let mesh = spawn_vat(&mut app, &animator, &material);
            app.update();
            app.update();

            let next = add_clip(&mut app, 2);
            let time = *app.world().resource::<Time>();
            app.world_mut()
                .get_mut::<VatAnimator>(mesh)
                .unwrap()
                .crossfade_to(next.clone(), 0.0, 0.25, &time);
            app.update();
            let tag = tag_of(&app, mesh) as usize;
            assert!(blend_buffer_of(&app, mesh)[tag].weight_rate > 0.0, "fading");

            for _ in 0..3 {
                app.update();
            }
            let animator = app.world().get::<VatAnimator>(mesh).unwrap();
            assert_eq!(animator.current_clip(), &next);
            assert!(animator.blend_clip().is_none());
            assert_eq!(instance_at(&app, mesh).start_frame, 2);
            assert_eq!(blend_buffer_of(&app, mesh)[tag], VatBlendData::default());
        }
    }
}
