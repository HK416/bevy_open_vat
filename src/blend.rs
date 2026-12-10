use core::time::Duration;

use bevy::{
    ecs::entity::EntityHashMap,
    mesh::{MeshTag, MeshVertexBufferLayoutRef},
    pbr::{ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline},
    platform::collections::HashMap,
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_resource::{
            AsBindGroup, CachedPipelineState, CachedRenderPipelineId, PipelineCache,
            PipelineDescriptor, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError,
        },
        storage::ShaderBuffer,
    },
    shader::ShaderRef,
};

use crate::{
    asset::VatAnimationClip,
    data::{VatAnimatedMeshes, VatAnimator, VatAnimatorOf, VatInstanceData},
    material::{OpenVatExtension, VatStandardMaterial},
    plugin::{OPENVAT_PREPASS_SHADER_HANDLE, OPENVAT_SHADER_HANDLE, VatSystems},
    system::{
        SlotMaterial, SlotTable, loaded_clip, track_clip_finish, update_instance_data, update_slots,
    },
};

/// Crossfades between clips. Add it next to a [`VatAnimator`] (for a scene, on the root) and
/// switch clips with [`play`](Self::play).
///
/// While a fade runs, every mesh the animator drives shows the pose being faded out mixed over the
/// animator's own pose, with a weight that falls linearly from 1 to 0. Pausing the animator pauses
/// the whole fade. Switching clips with [`VatAnimator::play`] directly cuts the fade. Meshes that
/// are not fading are drawn exactly as without this component.
#[derive(Component, Default, Debug, Clone, Reflect)]
pub struct VatTransitions {
    fade: Option<Fade>,
}

impl VatTransitions {
    /// Creates a component with no fade running.
    pub fn new() -> Self {
        Self::default()
    }

    /// Plays `clip` from its start on `animator`, fading out the pose shown now over
    /// `transition_duration`. `Duration::ZERO` switches instantly.
    ///
    /// The animator switches at once, so its clip, position and [`VatClipFinished`] refer to
    /// `clip` from this call on; the clip being faded out keeps playing as it did and never
    /// finishes. Interrupting a fade starts the new one from the pose on screen, frozen.
    ///
    /// Call it before [`VatSystems`], for example in `Update`, for the fade to show this frame.
    ///
    /// [`VatClipFinished`]: crate::data::VatClipFinished
    pub fn play(
        &mut self,
        animator: &mut VatAnimator,
        clip: Handle<VatAnimationClip>,
        transition_duration: Duration,
        time: &Time,
    ) {
        let now = time.elapsed_secs_f64();
        // A fade cut by a direct switch earlier this frame is not synced yet.
        let previous = self.fade.take().filter(|fade| fade.leads_into(animator));
        if !transition_duration.is_zero() {
            let source = match previous {
                Some(mut fade) => {
                    // A pause or resume since the last sync must land before the pose is read.
                    fade.set_playing(animator.is_playing(), time);
                    match fade.weight_at(now) {
                        // Only the outgoing pose shows, so it goes on as it is.
                        weight if weight >= 1.0 => fade.source,
                        weight if weight > 0.0 => {
                            fade.source.interrupted(animator.clone(), weight, now)
                        }
                        _ => Source::playing(animator.clone()),
                    }
                }
                None => Source::playing(animator.clone()),
            };
            self.fade = Some(Fade {
                source,
                weight: 1.0,
                duration: transition_duration.as_secs_f64(),
                anchor: now,
                playing: animator.is_playing(),
                loaded: true,
                clip: clip.id(),
            });
        }
        animator.play(clip, time);
        if let Some(fade) = &mut self.fade {
            fade.set_playing(true, time);
        }
    }

    /// Whether a fade is running, including one waiting for its clip to load.
    pub fn is_fading(&self) -> bool {
        self.fade.is_some()
    }

    /// The weight of the pose being faded out at `time`: 1 when a fade starts, 0 without one.
    ///
    /// Reflects pausing the animator and loading its clip once the plugin has seen them, in
    /// `PostUpdate`.
    pub fn outgoing_weight(&self, time: &Time) -> f32 {
        self.fade
            .as_ref()
            .map_or(0.0, |fade| fade.weight_at(time.elapsed_secs_f64()))
    }
}

/// A fade from `source` to the animator's clip.
#[derive(Debug, Clone, Reflect)]
struct Fade {
    source: Source,
    /// Weight of `source` at `anchor`.
    weight: f32,
    /// Seconds the weight takes to fall from 1 to 0.
    duration: f64,
    /// App time in seconds that `weight`, and a playing source's anchor, refer to.
    anchor: f64,
    /// The animator's play state the fade was last brought up to date with.
    playing: bool,
    /// Whether the animator's clip was loaded when last checked.
    loaded: bool,
    /// The clip the fade leads into; the animator switching to another one cuts the fade.
    clip: AssetId<VatAnimationClip>,
}

impl Fade {
    /// Whether `animator` still plays the clip the fade leads into; switching it directly cuts
    /// the fade.
    fn leads_into(&self, animator: &VatAnimator) -> bool {
        animator.current_clip().id() == self.clip
    }

    /// The weight only falls while the animator plays a loaded clip.
    fn running(&self) -> bool {
        self.playing && self.loaded
    }

    fn weight_at(&self, now: f64) -> f32 {
        if !self.running() {
            return self.weight;
        }
        (self.weight as f64 - (now - self.anchor) / self.duration).clamp(0.0, 1.0) as f32
    }

    /// App time at which the weight reaches 0, if it is falling.
    fn end_time(&self) -> Option<f64> {
        self.running()
            .then_some(self.anchor + self.weight as f64 * self.duration)
    }

    fn rebase(&mut self, now: f64) {
        self.weight = self.weight_at(now);
        self.anchor = now;
    }

    /// Follows the animator pausing or resuming: the source and the weight stop with it.
    fn set_playing(&mut self, playing: bool, time: &Time) -> bool {
        if playing == self.playing {
            return false;
        }
        self.rebase(time.elapsed_secs_f64());
        if let Source::Playing {
            animator,
            playing: own,
        } = &mut self.source
        {
            if !playing {
                animator.pause(time);
            } else if *own {
                animator.resume(time);
            }
        }
        self.playing = playing;
        true
    }

    /// The clip a playing source plays.
    fn outgoing_clip(&self) -> Option<&Handle<VatAnimationClip>> {
        match &self.source {
            Source::Playing { animator, .. } => Some(animator.current_clip()),
            _ => None,
        }
    }

    fn set_loaded(&mut self, loaded: bool, now: f64) -> bool {
        if loaded == self.loaded {
            return false;
        }
        self.rebase(now);
        self.loaded = loaded;
        true
    }
}

/// The pose being faded out.
#[derive(Debug, Clone, Reflect)]
enum Source {
    /// A copy of the animator from just before the switch, playing on. `playing` is its own play
    /// state, which applies while the fading animator plays.
    Playing {
        animator: VatAnimator,
        playing: bool,
    },
    /// Two absolute frames of the VAT texture and the weight of the second.
    Frozen { frames: [u32; 2], mix: f32 },
    /// The pose on screen when `play` interrupted a fade, frozen by `sync_transitions` once clip
    /// data is at hand: animators each sampled at an app time, and frames, with their weights.
    Pending {
        animators: Vec<(VatAnimator, f64, f32)>,
        frames: Vec<(u32, f32)>,
    },
}

impl Source {
    fn playing(animator: VatAnimator) -> Self {
        Self::Playing {
            playing: animator.is_playing(),
            animator,
        }
    }

    /// The pose of a fade from `self` to `current` with `self` at `weight`, to be frozen.
    fn interrupted(self, current: VatAnimator, weight: f32, now: f64) -> Self {
        let mut animators = vec![(current, now, 1.0 - weight)];
        let mut frames = Vec::new();
        match self {
            Self::Playing { animator, .. } => animators.push((animator, now, weight)),
            Self::Frozen {
                frames: [a, b],
                mix,
            } => {
                frames.extend([(a, weight * (1.0 - mix)), (b, weight * mix)]);
            }
            Self::Pending {
                animators: inner,
                frames: inner_frames,
            } => {
                animators.extend(inner.into_iter().map(|(a, at, w)| (a, at, w * weight)));
                frames.extend(inner_frames.into_iter().map(|(f, w)| (f, w * weight)));
            }
        }
        Self::Pending { animators, frames }
    }
}

/// Freezes a pending pose: each animator is reduced to its nearest frame at its instant, then the
/// two heaviest frames are kept. `None` if no clip data is available.
fn freeze(
    animators: &[(VatAnimator, f64, f32)],
    frames: &[(u32, f32)],
    clips: &Assets<VatAnimationClip>,
    time: &Time,
) -> Option<Source> {
    let now = time.elapsed_secs_f64();
    let wrap_base = now - time.elapsed_secs_wrapped_f64();
    let mut weighted = frames.to_vec();
    for (animator, at, weight) in animators {
        let Some(clip) = clips.get(animator.current_clip()) else {
            continue;
        };
        // Exactly this frame's `globals.time` when `at` is now.
        let t = if *at == now {
            time.elapsed_secs_wrapped()
        } else {
            (at - wrap_base) as f32
        };
        // The data the GPU got, so the frame kept is the one shown.
        let data = finite(animator.instance_data(clip, wrap_base));
        let (curr, next, blend) = sample_frames(&data, t);
        weighted.push((if blend < 0.5 { curr } else { next }, *weight));
    }
    two_heaviest(weighted)
}

/// Merges equal frames, keeps the two heaviest and renormalizes their weights.
fn two_heaviest(mut weighted: Vec<(u32, f32)>) -> Option<Source> {
    weighted.retain(|(_, weight)| *weight > 0.0);
    weighted.sort_unstable_by_key(|(frame, _)| *frame);
    weighted.dedup_by(|later, kept| {
        let same = later.0 == kept.0;
        if same {
            kept.1 += later.1;
        }
        same
    });
    weighted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    match weighted[..] {
        [] => None,
        [(frame, _)] => Some(Source::Frozen {
            frames: [frame, frame],
            mix: 0.0,
        }),
        [(a, wa), (b, wb), ..] => Some(Source::Frozen {
            frames: [a, b],
            mix: wb / (wa + wb),
        }),
    }
}

/// The frames `vat_sample` in `openvat_common.wesl` reads for `data` at shader time `time`, before
/// wrapping them by the texture's frame count, and the weight of the second one.
fn sample_frames(data: &VatInstanceData, time: f32) -> (u32, u32, f32) {
    let progress = time * data.rate + data.offset;
    let (start, count) = (data.start_frame, data.frame_count);
    // WGSL's `fract`, which differs from `f32::fract` below zero.
    let fract = |x: f32| x - x.floor();
    if count == 0 {
        (start, start, 0.0)
    } else if data.looping != 0 {
        let local = fract(progress) * count as f32;
        let k = (local as u32).min(count - 1);
        // Pose 0 is the clip's first pose, stored at `end`.
        let curr = if k == 0 { start + count } else { start + k };
        (curr, start + k + 1, fract(local))
    } else {
        let local = progress.clamp(0.0, 1.0) * (count - 1) as f32;
        let k = (local as u32).min(count - 1);
        let curr = start + 1 + k;
        (curr, (curr + 1).min(start + count), local - k as f32)
    }
}

/// One slot of a fading mesh: both poses and the outgoing pose's weight. Mirrors
/// `VatBlendInstance` in `openvat_common.wesl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, ShaderType, bytemuck::Pod, bytemuck::Zeroable)]
struct VatBlendInstance {
    /// The animator's clip.
    current: VatInstanceData,
    /// The clip being faded out, unless `frozen` is set.
    outgoing: VatInstanceData,
    /// The frames of a frozen outgoing pose, and the weight of the second.
    frozen_frame_a: u32,
    frozen_frame_b: u32,
    frozen_mix: f32,
    /// Non-zero when the outgoing pose is the frozen frames.
    frozen: u32,
    /// The outgoing weight is `saturate(globals.time * weight_rate + weight_offset)`.
    weight_rate: f32,
    weight_offset: f32,
}

/// The slot data of a mesh driven by `animator`, fading as `fade` says.
fn blend_slot(
    animator: &VatAnimator,
    fade: Option<&Fade>,
    clips: &Assets<VatAnimationClip>,
    wrap_base: f64,
) -> VatBlendInstance {
    let layer = |animator: &VatAnimator| {
        clips
            .get(animator.current_clip())
            .map(|clip| finite(animator.instance_data(clip, wrap_base)))
            .unwrap_or_default()
    };
    let mut slot = VatBlendInstance {
        current: layer(animator),
        ..default()
    };
    let Some(fade) = fade else {
        return slot;
    };
    match fade.source {
        Source::Playing { ref animator, .. } => slot.outgoing = layer(animator),
        Source::Frozen {
            frames: [a, b],
            mix,
        } => {
            (slot.frozen_frame_a, slot.frozen_frame_b) = (a, b);
            slot.frozen_mix = mix;
            slot.frozen = 1;
        }
        // Frozen before slots are written; shows the current pose until then.
        Source::Pending { .. } => return slot,
    }
    if fade.running() {
        // weight = W - (t + wrap_base - anchor) / duration, for shader time t.
        slot.weight_rate = (-1.0 / fade.duration) as f32;
        slot.weight_offset =
            (fade.weight as f64 + (fade.anchor - wrap_base) / fade.duration) as f32;
    } else {
        slot.weight_offset = fade.weight;
    }
    slot
}

/// `data` with a non-finite rate or offset (from a non-finite speed) replaced by a still pose.
fn finite(data: VatInstanceData) -> VatInstanceData {
    if data.rate.is_finite() && data.offset.is_finite() {
        data
    } else {
        VatInstanceData {
            rate: 0.0,
            offset: 0.0,
            ..data
        }
    }
}

/// The material of meshes that are fading: their plain material's values, with a buffer of
/// [`VatBlendInstance`] slots.
type VatBlendMaterial = ExtendedMaterial<StandardMaterial, OpenVatBlendExtension>;

/// [`OpenVatExtension`] for meshes that are fading: the same bindings, but each slot of the
/// storage buffer holds both poses, and the shader is compiled with `VAT_BLEND`.
#[derive(Debug, Clone, Asset, AsBindGroup, Reflect)]
struct OpenVatBlendExtension {
    #[texture(100, visibility(vertex), filterable = false)]
    vat_texture: Handle<Image>,
    #[uniform(102, visibility(vertex))]
    min_pos: Vec3,
    #[uniform(102, visibility(vertex))]
    frame_count: u32,
    #[uniform(102, visibility(vertex))]
    max_pos: Vec3,
    #[storage(103, visibility(vertex), read_only)]
    instance: Handle<ShaderBuffer>,
}

impl OpenVatBlendExtension {
    fn new(plain: &OpenVatExtension, instance: Handle<ShaderBuffer>) -> Self {
        Self {
            vat_texture: plain.vat_texture.clone(),
            min_pos: plain.min_pos,
            frame_count: plain.frame_count,
            max_pos: plain.max_pos,
            instance,
        }
    }
}

impl MaterialExtension for OpenVatBlendExtension {
    fn vertex_shader() -> ShaderRef {
        OPENVAT_SHADER_HANDLE.into()
    }

    fn prepass_vertex_shader() -> ShaderRef {
        OPENVAT_PREPASS_SHADER_HANDLE.into()
    }

    // Runs for the main pass and for the prepass and shadow pipelines alike.
    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        descriptor.vertex.shader_defs.push("VAT_BLEND".into());
        Ok(())
    }
}

impl SlotMaterial for VatBlendMaterial {
    type Slot = VatBlendInstance;
    fn slot_buffer(&self) -> &Handle<ShaderBuffer> {
        &self.extension.instance
    }
}

/// Every entity with a fade, and the app time its weight reaches 0 if it is falling.
#[derive(Resource, Default)]
struct ActiveFades(EntityHashMap<Option<f64>>);

/// The plain material a fading mesh returns to. A copy of the mesh needs it too.
#[derive(Component, Clone)]
struct FadingFrom(Handle<VatStandardMaterial>);

/// Meshes that got a VAT material or a link since the last swap, which may have to join or leave
/// a fade.
#[derive(Resource, Default)]
struct SwapCandidates(Vec<Entity>);

fn queue_swap_candidate(
    insert: On<
        Insert<(
            MeshMaterial3d<VatStandardMaterial>,
            MeshMaterial3d<VatBlendMaterial>,
            VatAnimatorOf,
        )>,
    >,
    mut candidates: ResMut<SwapCandidates>,
) {
    candidates.0.push(insert.entity);
}

/// Ends the fade of an animator as it is removed, so an animator inserted before the removal is
/// seen in `PostUpdate` does not inherit it, while a fade started on that one survives.
fn end_fade_with_animator(
    remove: On<Remove<VatAnimator>>,
    mut transitions: Query<&mut VatTransitions>,
) {
    if let Ok(mut transitions) = transitions.get_mut(remove.entity)
        && transitions.fade.is_some()
    {
        transitions.fade = None;
    }
}

/// What to do while the pipelines of the blend material compile.
///
/// A mesh is drawn with a second material while it fades (see [`VatTransitions`]). The first time
/// a given mesh and material combination fades, the render pipelines of that material have to be
/// compiled, and Bevy does not draw a mesh whose pipeline is still compiling.
///
/// The compilation takes a frame or two once the graphics driver has cached the shaders, and
/// noticeably longer the first time an application runs.
///
/// This only concerns the blend material's pipelines: plain VAT meshes and everything else compile
/// as Bevy does by default, so an app that never fades sees no difference. It has no effect on
/// macOS and the web, where Bevy always compiles pipelines synchronously.
///
/// It can be changed at any time, for example `Blocking` while loading and `Async` during
/// gameplay.
#[derive(Resource, ExtractResource, Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[extract_app(RenderApp)]
pub enum VatPipelineCompilation {
    /// Wait for them, so a mesh is never missing when its first fade starts. Costs one stall, as
    /// long as the compilation, the first time a mesh and material combination fades. (default)
    #[default]
    Blocking,
    /// Bevy's default: never stall, but a mesh is missing until its pipelines are ready when its
    /// first fade starts.
    Async,
}

/// Initializes [`VatPipelineCompilation`] and, in apps that render, the wait it asks for.
fn pipeline_compilation(app: &mut App) {
    app.init_resource::<VatPipelineCompilation>();
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
        return;
    };
    render_app.add_systems(
        Render,
        block_on_blend_pipelines
            .run_if(resource_exists_and_equals(VatPipelineCompilation::Blocking))
            // Late enough that this frame's pipelines are queued, early enough that none is drawn.
            .after(RenderSystems::PrepareBindGroups)
            .before(RenderSystems::Render),
    );
    app.add_plugins(ExtractResourcePlugin::<VatPipelineCompilation>::default());
}

/// Finishes compiling the blend material's pipelines that are still compiling in the background.
fn block_on_blend_pipelines(mut cache: ResMut<PipelineCache>) {
    // Starts the pipelines queued this frame; Bevy's own call before drawing finds them started.
    cache.process_queue();
    let compiling: Vec<usize> = cache
        .waiting_pipelines()
        .filter(|&id| {
            cache.pipelines().nth(id).is_some_and(|pipeline| {
                match (&pipeline.state, &pipeline.descriptor) {
                    (
                        CachedPipelineState::Creating(_),
                        PipelineDescriptor::RenderPipelineDescriptor(descriptor),
                    ) => is_blend_pipeline(descriptor),
                    _ => false,
                }
            })
        })
        .collect();
    for id in compiling {
        cache.block_on_render_pipeline(CachedRenderPipelineId::new(id));
    }
}

/// Whether `descriptor` belongs to the blend material: a VAT vertex shader compiled with
/// `VAT_BLEND`, as [`OpenVatBlendExtension::specialize`] makes it for every pass.
fn is_blend_pipeline(descriptor: &RenderPipelineDescriptor) -> bool {
    let vertex = &descriptor.vertex;
    (vertex.shader == OPENVAT_SHADER_HANDLE || vertex.shader == OPENVAT_PREPASS_SHADER_HANDLE)
        && vertex.shader_defs.contains(&"VAT_BLEND".into())
}

/// Registers the blend material and the fade systems. Called by [`OpenVatPlugin`].
///
/// [`OpenVatPlugin`]: crate::plugin::OpenVatPlugin
pub(crate) fn build(app: &mut App) {
    app.add_plugins(MaterialPlugin::<VatBlendMaterial>::default())
        .add_plugins(pipeline_compilation)
        .init_resource::<ActiveFades>()
        .init_resource::<SwapCandidates>()
        .add_observer(queue_swap_candidate)
        .add_observer(end_fade_with_animator)
        .add_systems(
            PostUpdate,
            (
                (sync_transitions, swap_materials, ApplyDeferred)
                    .chain()
                    .before(update_instance_data),
                update_blend_slots
                    .after(update_instance_data)
                    .before(track_clip_finish),
            )
                .in_set(VatSystems),
        );
}

/// Brings every fade up to date with its animator: a clip switched with [`VatAnimator::play`] cuts
/// it, pausing stops it, the weight only falls once the clip is loaded, an interrupted pose is
/// frozen, and a fade whose weight reached 0, or whose outgoing clip is gone, ends.
///
/// Like `track_clip_finish`, it only looks at animators or transitions that changed, at every fade
/// when a clip loads or is removed, and otherwise at the deadlines of falling weights.
fn sync_transitions(
    time: Res<Time>,
    clips: Res<Assets<VatAnimationClip>>,
    mut clip_events: MessageReader<AssetEvent<VatAnimationClip>>,
    mut fades: ParamSet<(
        Query<
            (Entity, &VatAnimator, &mut VatTransitions),
            Or<(Changed<VatAnimator>, Changed<VatTransitions>)>,
        >,
        Query<(&VatAnimator, &mut VatTransitions)>,
    )>,
    mut removed_animators: RemovedComponents<VatAnimator>,
    mut removed_transitions: RemovedComponents<VatTransitions>,
    mut active: ResMut<ActiveFades>,
) {
    let active = &mut active.0;
    // Their fades ended with them (see `end_fade_with_animator`); a fade started since is re-added
    // below.
    for entity in removed_animators.read().chain(removed_transitions.read()) {
        active.remove(&entity);
    }

    let sync = |active: &mut EntityHashMap<_>,
                entity,
                animator: &VatAnimator,
                mut transitions: Mut<VatTransitions>| {
        if sync_fade(
            &mut transitions.bypass_change_detection().fade,
            animator,
            &clips,
            &time,
        ) {
            transitions.set_changed();
        }
        match &transitions.fade {
            Some(fade) => active.insert(entity, fade.end_time()),
            None => active.remove(&entity),
        };
    };
    for (entity, animator, transitions) in &mut fades.p0() {
        sync(active, entity, animator, transitions);
    }

    // A clip that loads can start a waiting weight; one that is removed ends a fade out of it.
    let clips_changed = clip_events
        .read()
        .filter(|event| loaded_clip(event).is_some() || matches!(event, AssetEvent::Removed { .. }))
        .count()
        > 0;
    let now = time.elapsed_secs_f64();
    let due: Vec<Entity> = active
        .iter()
        .filter(|(_, end)| clips_changed || end.is_some_and(|end| end <= now))
        .map(|(entity, _)| *entity)
        .collect();
    let mut all = fades.p1();
    for entity in due {
        match all.get_mut(entity) {
            Ok((animator, transitions)) => sync(active, entity, animator, transitions),
            Err(_) => {
                active.remove(&entity);
            }
        }
    }
}

/// Brings `fade` up to date with `animator` now. Returns whether it changed.
fn sync_fade(
    fade: &mut Option<Fade>,
    animator: &VatAnimator,
    clips: &Assets<VatAnimationClip>,
    time: &Time,
) -> bool {
    let Some(current) = fade else {
        return false;
    };
    let now = time.elapsed_secs_f64();
    let mut changed = current.set_playing(animator.is_playing(), time);
    changed |= current.set_loaded(clips.contains(animator.current_clip()), now);
    if let Source::Pending { animators, frames } = &current.source {
        if let Some(frozen) = freeze(animators, frames, clips, time) {
            current.source = frozen;
        }
        changed = true;
    }
    let keep = current.leads_into(animator)
        && current.weight_at(now) > 0.0
        && match &current.source {
            Source::Playing { .. } => current.outgoing_clip().is_some_and(|c| clips.contains(c)),
            Source::Frozen { .. } => true,
            // Nothing to freeze: no clip data at all.
            Source::Pending { .. } => false,
        };
    if !keep {
        *fade = None;
        return true;
    }
    changed
}

/// Puts each mesh on the blend material exactly while the animator driving it has a fade, and
/// back on its plain material otherwise, in the frame that changes it.
///
/// Looks only at meshes of animators whose transitions changed or went away, meshes that lost
/// their link, and meshes that got a VAT material or a link (see `queue_swap_candidate`), such
/// as a copy of a fading mesh. A blend material is made from a plain material on first use and
/// kept until the plain material is dropped, following its changes.
fn swap_materials(
    mut commands: Commands,
    changed: Query<(Entity, Option<&VatAnimatedMeshes>), Changed<VatTransitions>>,
    mut removed_transitions: RemovedComponents<VatTransitions>,
    mut removed_animators: RemovedComponents<VatAnimator>,
    mut removed_links: RemovedComponents<VatAnimatorOf>,
    animated: Query<&VatAnimatedMeshes>,
    mut candidates: ResMut<SwapCandidates>,
    meshes: Query<(
        Option<&MeshMaterial3d<VatStandardMaterial>>,
        Option<&MeshMaterial3d<VatBlendMaterial>>,
        Option<&FadingFrom>,
        Has<VatAnimator>,
        Option<&VatAnimatorOf>,
    )>,
    transitions: Query<&VatTransitions, With<VatAnimator>>,
    mut plain_materials: ResMut<Assets<VatStandardMaterial>>,
    mut blend_materials: ResMut<Assets<VatBlendMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut plain_events: MessageReader<AssetEvent<VatStandardMaterial>>,
    mut cache: Local<HashMap<AssetId<VatStandardMaterial>, Handle<VatBlendMaterial>>>,
) {
    for event in plain_events.read() {
        match *event {
            // An edit, or its texture compacted: the blend material follows, keeping its buffer.
            AssetEvent::Modified { id } => {
                if let (Some(blend), Some(plain)) = (cache.get(&id), plain_materials.get(id))
                    && let Some(mut blend) = blend_materials.get_mut(blend)
                {
                    let instance = blend.extension.instance.clone();
                    blend.base = plain.base.clone();
                    blend.extension = OpenVatBlendExtension::new(&plain.extension, instance);
                }
            }
            AssetEvent::Removed { id } => {
                cache.remove(&id);
            }
            _ => {}
        }
    }

    let mut visit = core::mem::take(&mut candidates.0);
    for (source, linked) in &changed {
        visit.push(source);
        visit.extend(linked.into_iter().flat_map(VatAnimatedMeshes::iter));
    }
    for source in removed_transitions.read().chain(removed_animators.read()) {
        visit.push(source);
        if let Ok(linked) = animated.get(source) {
            visit.extend(linked.iter());
        }
    }
    visit.extend(removed_links.read());
    visit.sort_unstable();
    visit.dedup();

    for mesh in visit {
        let Ok((plain, blend, from, own, link)) = meshes.get(mesh) else {
            continue;
        };
        let source = if own {
            Some(mesh)
        } else {
            link.map(|link| link.0)
        };
        let fading = source
            .and_then(|source| transitions.get(source).ok())
            .is_some_and(VatTransitions::is_fading);
        let (from, recovered) = match (from, blend) {
            (Some(from), _) => (Some(from.0.clone()), false),
            // A copy can come without `FadingFrom`: find the plain material of its blend material.
            (None, Some(blend)) => {
                let found = cache
                    .iter()
                    .find(|(_, cached)| cached.id() == blend.0.id())
                    .and_then(|(&id, _)| plain_materials.get_strong_handle(id));
                (found, true)
            }
            (None, None) => (None, false),
        };
        match (fading, plain, from) {
            // Joining a fade, or rebuilt from a new `StandardMaterial` while fading.
            (true, Some(plain), _) => {
                let blend = match cache.get(&plain.0.id()) {
                    Some(blend) => blend.clone(),
                    None => {
                        let Some(source) = plain_materials.get(&plain.0) else {
                            continue;
                        };
                        let instance =
                            buffers.add(ShaderBuffer::from(vec![VatBlendInstance::default()]));
                        let blend = blend_materials.add(ExtendedMaterial {
                            base: source.base.clone(),
                            extension: OpenVatBlendExtension::new(&source.extension, instance),
                        });
                        cache.insert(plain.0.id(), blend.clone());
                        blend
                    }
                };
                commands
                    .entity(mesh)
                    .remove::<MeshMaterial3d<VatStandardMaterial>>()
                    .insert((MeshMaterial3d(blend), FadingFrom(plain.0.clone())));
            }
            (true, None, Some(from)) if recovered => {
                commands.entity(mesh).insert(FadingFrom(from));
            }
            (false, None, Some(from)) => {
                commands
                    .entity(mesh)
                    .remove::<(MeshMaterial3d<VatBlendMaterial>, FadingFrom)>()
                    .insert(MeshMaterial3d(from));
            }
            // Rebuilt while leaving the fade: the new plain material stays.
            (false, Some(_), Some(_)) => {
                commands
                    .entity(mesh)
                    .remove::<(MeshMaterial3d<VatBlendMaterial>, FadingFrom)>();
            }
            _ => {}
        }
    }
}

/// `update_instance_data` for meshes on the blend material. A mesh is also dirty when its
/// animator's transitions changed or the outgoing clip loaded.
fn update_blend_slots(
    mut meshes: Query<(
        Entity,
        &mut MeshTag,
        &MeshMaterial3d<VatBlendMaterial>,
        Option<&VatAnimator>,
        Option<&VatAnimatorOf>,
    )>,
    changed_meshes: Query<
        Entity,
        (
            With<MeshMaterial3d<VatBlendMaterial>>,
            Or<(
                Changed<MeshMaterial3d<VatBlendMaterial>>,
                Changed<VatAnimatorOf>,
            )>,
        ),
    >,
    changed_sources: Query<
        (Entity, Option<&VatAnimatedMeshes>),
        (
            With<VatTransitions>,
            Or<(Changed<VatAnimator>, Changed<VatTransitions>)>,
        ),
    >,
    sources: Query<(Entity, &VatAnimator, Option<&VatAnimatedMeshes>), With<VatTransitions>>,
    transitions: Query<&VatTransitions>,
    animated: Query<&VatAnimatedMeshes>,
    mut removed_meshes: RemovedComponents<MeshMaterial3d<VatBlendMaterial>>,
    mut removed_links: RemovedComponents<VatAnimatorOf>,
    mut removed_sources: RemovedComponents<VatAnimator>,
    mut clip_events: MessageReader<AssetEvent<VatAnimationClip>>,
    time: Res<Time>,
    mut last_wrap_base: Local<f64>,
    clips: Res<Assets<VatAnimationClip>>,
    materials: Res<Assets<VatBlendMaterial>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut slots: Local<SlotTable<VatBlendMaterial>>,
) {
    let fade = |source| transitions.get(source).ok().and_then(|t| t.fade.as_ref());
    update_slots(
        &mut slots,
        &mut meshes,
        &changed_meshes,
        &changed_sources,
        &sources,
        &animated,
        &mut removed_meshes,
        &mut removed_links,
        &mut removed_sources,
        &mut clip_events,
        &time,
        &mut last_wrap_base,
        &materials,
        &mut buffers,
        |source, animator, loaded| {
            let outgoing = fade(source).and_then(Fade::outgoing_clip);
            core::iter::once(animator.current_clip())
                .chain(outgoing)
                .any(|clip| loaded.contains(&clip.id()))
        },
        |source, animator, wrap_base| blend_slot(animator, fade(source), &clips, wrap_base),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        data::VatClipFinished,
        system::tests::{remap_handle, std_material, test_app, vat_system_types},
    };
    use bevy::{
        ecs::schedule::ScheduleLabel,
        render::{ExtractSchedule, extract_plugin::ExtractPlugin, render_resource::VertexState},
        time::TimeUpdateStrategy,
    };
    use core::any::TypeId;

    /// One frame. A power of two, like the clip frame times, so every instant is exact.
    const STEP: Duration = Duration::from_millis(125);

    fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    type Edit = Box<dyn FnOnce(Mut<VatAnimator>, Mut<VatTransitions>, &Time) + Send + Sync>;

    /// Edits applied in the next frame's `Update`, where user code would make them.
    #[derive(Resource, Default)]
    struct Edits(Vec<(Entity, Edit)>);

    fn apply_edits(
        mut edits: ResMut<Edits>,
        time: Res<Time>,
        mut query: Query<(&mut VatAnimator, &mut VatTransitions)>,
    ) {
        for (entity, edit) in edits.0.drain(..) {
            let (animator, transitions) = query.get_mut(entity).unwrap();
            edit(animator, transitions, &time);
        }
    }

    /// The clip of every `VatClipFinished`, in trigger order.
    #[derive(Resource, Default)]
    struct Finished(Vec<Handle<VatAnimationClip>>);

    /// A render-less app whose clock starts at 0 s and advances one `STEP` per frame.
    fn app() -> App {
        let mut app = test_app();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(STEP))
            .init_resource::<Edits>()
            .init_resource::<Finished>()
            .add_systems(Update, apply_edits)
            .add_observer(|finished: On<VatClipFinished>, mut log: ResMut<Finished>| {
                log.0.push(finished.clip.clone());
            });
        // The first update only starts the clock.
        app.update();
        app
    }

    /// A clip of `frames` frames after `start`, at 8 fps.
    fn clip(app: &mut App, start: u32, frames: u32, looping: bool) -> Handle<VatAnimationClip> {
        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .add(VatAnimationClip {
                start_frame: start,
                end_frame: start + frames,
                frame_rate: 8.0,
                looping,
            })
    }

    fn animator(app: &mut App, clip: &Handle<VatAnimationClip>) -> VatAnimator {
        let remap = remap_handle(app);
        let image = app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default());
        VatAnimator::new(remap, image, clip.clone())
    }

    /// An entity that is an animator with transitions and its own mesh, after two frames.
    fn spawn(app: &mut App, animator: VatAnimator) -> Entity {
        let material = std_material(app);
        spawn_on(app, animator, &material)
    }

    fn spawn_on(
        app: &mut App,
        animator: VatAnimator,
        material: &Handle<StandardMaterial>,
    ) -> Entity {
        let entity = app
            .world_mut()
            .spawn((
                animator,
                VatTransitions::new(),
                MeshMaterial3d(material.clone()),
            ))
            .id();
        run(app, 2);
        entity
    }

    fn run(app: &mut App, frames: usize) {
        for _ in 0..frames {
            app.update();
        }
    }

    /// Runs a frame that applies `edit` to `entity` in `Update`.
    fn frame_with(
        app: &mut App,
        entity: Entity,
        edit: impl FnOnce(Mut<VatAnimator>, Mut<VatTransitions>, &Time) + Send + Sync + 'static,
    ) {
        app.world_mut()
            .resource_mut::<Edits>()
            .0
            .push((entity, Box::new(edit)));
        app.update();
    }

    /// Runs a frame that fades `entity` to `clip`.
    fn fade_to(app: &mut App, entity: Entity, clip: &Handle<VatAnimationClip>, duration: Duration) {
        let clip = clip.clone();
        frame_with(app, entity, move |mut animator, mut transitions, time| {
            transitions.play(&mut animator, clip, duration, time);
        });
    }

    fn now(app: &App) -> Time {
        *app.world().resource::<Time>()
    }

    fn has<C: Component>(app: &App, entity: Entity) -> bool {
        app.world().get::<C>(entity).is_some()
    }

    fn animator_of(app: &App, entity: Entity) -> &VatAnimator {
        app.world().get::<VatAnimator>(entity).unwrap()
    }

    fn transitions_of(app: &App, entity: Entity) -> &VatTransitions {
        app.world().get::<VatTransitions>(entity).unwrap()
    }

    fn tag_of(app: &App, entity: Entity) -> usize {
        app.world().get::<MeshTag>(entity).unwrap().value as usize
    }

    fn buffer<T: bytemuck::Pod>(app: &App, handle: &Handle<ShaderBuffer>) -> Vec<T> {
        app.world()
            .resource::<Assets<ShaderBuffer>>()
            .get(handle)
            .unwrap()
            .cast_slice::<T>()
            .unwrap()
            .to_vec()
    }

    fn blend_buffer_of(app: &App, mesh: Entity) -> Handle<ShaderBuffer> {
        let material = app.world().get::<MeshMaterial3d<VatBlendMaterial>>(mesh);
        let materials = app.world().resource::<Assets<VatBlendMaterial>>();
        materials
            .get(&material.unwrap().0)
            .unwrap()
            .extension
            .instance
            .clone()
    }

    fn plain_buffer_of(app: &App, mesh: Entity) -> Handle<ShaderBuffer> {
        let material = app.world().get::<MeshMaterial3d<VatStandardMaterial>>(mesh);
        let materials = app.world().resource::<Assets<VatStandardMaterial>>();
        materials
            .get(&material.unwrap().0)
            .unwrap()
            .extension
            .instance
            .clone()
    }

    /// The slot of a mesh on the blend material.
    fn blend_slot_of(app: &App, mesh: Entity) -> VatBlendInstance {
        assert_fading(app, mesh, true);
        buffer(app, &blend_buffer_of(app, mesh))[tag_of(app, mesh)]
    }

    /// The slot of a mesh on its plain material.
    fn plain_slot_of(app: &App, mesh: Entity) -> VatInstanceData {
        assert_fading(app, mesh, false);
        buffer(app, &plain_buffer_of(app, mesh))[tag_of(app, mesh)]
    }

    /// Asserts that `mesh` has exactly one VAT material: the blend one if `fading`.
    fn assert_fading(app: &App, mesh: Entity, fading: bool) {
        let blend = has::<MeshMaterial3d<VatBlendMaterial>>(app, mesh);
        let plain = has::<MeshMaterial3d<VatStandardMaterial>>(app, mesh);
        assert_eq!(
            (blend, plain),
            (fading, !fading),
            "(blend material, plain material) of a mesh that is {}fading",
            if fading { "" } else { "not " }
        );
    }

    /// What the plain shader gets for `animator` now.
    fn expected_instance(app: &App, animator: &VatAnimator) -> VatInstanceData {
        let time = now(app);
        let wrap_base = time.elapsed_secs_f64() - time.elapsed_secs_wrapped_f64();
        let clips = app.world().resource::<Assets<VatAnimationClip>>();
        animator.instance_data(clips.get(animator.current_clip()).unwrap(), wrap_base)
    }

    /// The outgoing weight the shader computes for `slot` at shader time `t`.
    fn shader_weight(slot: &VatBlendInstance, t: f32) -> f32 {
        let raw = t * slot.weight_rate + slot.weight_offset;
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    fn weight_now(app: &App, mesh: Entity) -> f32 {
        shader_weight(&blend_slot_of(app, mesh), now(app).elapsed_secs_wrapped())
    }

    /// A layer's progress in clip cycles at this frame's shader time.
    fn progress(app: &App, data: &VatInstanceData) -> f32 {
        now(app).elapsed_secs_wrapped() * data.rate + data.offset
    }

    /// Whether two progress values are the same point of a looping clip.
    fn same_cycle(a: f32, b: f32) -> bool {
        let d = (a - b).rem_euclid(1.0);
        d < 1e-4 || d > 1.0 - 1e-4
    }

    /// The pose `slot` shows at shader time `t`, as the weighted mean of the frames it reads.
    fn pose(slot: &VatBlendInstance, t: f32) -> f32 {
        let at = |(a, b, mix): (u32, u32, f32)| a as f32 * (1.0 - mix) + b as f32 * mix;
        let outgoing = if slot.frozen != 0 {
            (slot.frozen_frame_a, slot.frozen_frame_b, slot.frozen_mix)
        } else {
            sample_frames(&slot.outgoing, t)
        };
        let weight = shader_weight(slot, t);
        at(sample_frames(&slot.current, t)) * (1.0 - weight) + at(outgoing) * weight
    }

    fn active_fades(app: &App) -> usize {
        app.world().resource::<ActiveFades>().0.len()
    }

    /// A root that is an animator with transitions, and one child mesh, after two frames.
    fn root_with_mesh(app: &mut App, clip: &Handle<VatAnimationClip>) -> (Entity, Entity) {
        let material = std_material(app);
        let animator = animator(app, clip);
        let root = app
            .world_mut()
            .spawn((animator, VatTransitions::new()))
            .id();
        let mesh = app
            .world_mut()
            .spawn((MeshMaterial3d(material), ChildOf(root)))
            .id();
        run(app, 2);
        (root, mesh)
    }

    #[test]
    fn play_switches_the_animator_at_once_and_only_its_clip_finishes() {
        let mut app = app();
        let attack = clip(&mut app, 0, 8, false); // 1 s
        let idle = clip(&mut app, 8, 4, false); // 0.5 s
        let animator = animator(&mut app, &attack);
        let entity = spawn(&mut app, animator);
        run(&mut app, 3);

        // At 0.75 s; attack would end at 1 s, mid-fade, and idle ends at 1.25 s.
        fade_to(&mut app, entity, &idle, ms(1000));
        let (animator, time) = (animator_of(&app, entity), now(&app));
        assert_eq!(animator.current_clip(), &idle);
        assert_eq!(animator.elapsed(&time), 0.0);
        assert!(animator.is_playing());
        assert!(transitions_of(&app, entity).is_fading());

        run(&mut app, 6);
        assert_eq!(app.world().resource::<Finished>().0, [idle]);
    }

    #[test]
    fn a_fade_is_on_screen_from_its_first_frame_to_its_last() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        let (plain_tag, plain_buffer) = (tag_of(&app, entity), plain_buffer_of(&app, entity));

        fade_to(&mut app, entity, &run_clip, ms(375));
        let slot = blend_slot_of(&app, entity);
        assert_eq!(
            slot.current,
            expected_instance(&app, animator_of(&app, entity))
        );
        assert_eq!(slot.outgoing.start_frame, 0, "the walk clip is faded out");
        assert_eq!(weight_now(&app, entity), 1.0);
        assert_eq!(
            buffer::<VatInstanceData>(&app, &plain_buffer)[plain_tag],
            VatInstanceData::default(),
            "the plain slot is freed"
        );

        run(&mut app, 2);
        assert!(weight_now(&app, entity) > 0.0);
        run(&mut app, 1);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
        assert!(!transitions_of(&app, entity).is_fading());
        assert_eq!(active_fades(&app), 0);
    }

    #[test]
    fn the_weight_falls_linearly_while_the_outgoing_clip_plays_on() {
        let mut app = app();
        let walk = clip(&mut app, 0, 16, true); // 2 s
        let run_clip = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk).with_speed(0.5);
        let entity = spawn(&mut app, animator);
        let before = animator_of(&app, entity).clone();

        fade_to(&mut app, entity, &run_clip, ms(1000));
        let start = now(&app).elapsed_secs_f64();
        for _ in 0..8 {
            let time = now(&app);
            let expected = 1.0 - (time.elapsed_secs_f64() - start) as f32;
            assert!((weight_now(&app, entity) - expected).abs() < 1e-5);
            assert_eq!(
                transitions_of(&app, entity).outgoing_weight(&time),
                expected
            );
            let slot = blend_slot_of(&app, entity);
            // Walk goes on from where it was, at its own speed.
            assert!(same_cycle(
                progress(&app, &slot.outgoing),
                before.elapsed(&time) / 2.0
            ));
            app.update();
        }
        assert!(!transitions_of(&app, entity).is_fading());
    }

    #[test]
    fn an_ending_fade_leaves_the_animator_alone() {
        #[derive(Resource, Default)]
        struct AnimatorChanges(usize);
        let mut app = app();
        app.init_resource::<AnimatorChanges>().add_systems(
            Last,
            |animators: Query<Ref<VatAnimator>>, mut changes: ResMut<AnimatorChanges>| {
                changes.0 += animators.iter().filter(|a| a.is_changed()).count();
            },
        );
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(250));
        app.world_mut().resource_mut::<AnimatorChanges>().0 = 0;

        run(&mut app, 3);
        assert!(!transitions_of(&app, entity).is_fading());
        assert_fading(&app, entity, false);
        assert_eq!(app.world().resource::<AnimatorChanges>().0, 0);
        assert_eq!(animator_of(&app, entity).current_clip(), &run_clip);
    }

    #[test]
    fn a_zero_duration_cuts_and_cancels_a_running_fade() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, false);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);

        fade_to(&mut app, entity, &run_clip, Duration::ZERO);
        assert!(!transitions_of(&app, entity).is_fading());
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );

        fade_to(&mut app, entity, &walk, ms(500));
        run(&mut app, 1);
        assert_fading(&app, entity, true);
        fade_to(&mut app, entity, &jump, Duration::ZERO);
        assert!(!transitions_of(&app, entity).is_fading());
        assert_eq!(animator_of(&app, entity).current_clip(), &jump);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
        assert_eq!(active_fades(&app), 0);
    }

    #[test]
    fn interrupting_a_fade_starts_from_the_pose_on_screen() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk).with_speed(0.85);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(1000)); // at 0.375 s
        run(&mut app, 2);

        // At 0.75 s walk shows frame 5.1 at weight 0.625 and run frame 10.55.
        let live = blend_slot_of(&app, entity);
        fade_to(&mut app, entity, &jump, ms(1000));
        let t = now(&app).elapsed_secs_wrapped();
        let frozen = blend_slot_of(&app, entity);
        assert_eq!(animator_of(&app, entity).current_clip(), &jump);
        assert_eq!(frozen.frozen, 1);
        assert_eq!((frozen.frozen_frame_a, frozen.frozen_frame_b), (5, 11));
        assert!((frozen.frozen_mix - 0.375).abs() < 1e-5);
        assert_eq!(shader_weight(&frozen, t), 1.0);
        // Exact up to half a frame per clip: walk moved 0.1 frames and run 0.45, by weight.
        assert!((pose(&live, t) - (5.1 * 0.625 + 10.55 * 0.375)).abs() < 1e-3);
        assert!((pose(&frozen, t) - pose(&live, t)).abs() <= 0.1 * 0.625 + 0.45 * 0.375 + 1e-3);

        // Half-way through, jump (frame 19.4) at 0.5 and the frozen frames at 0.3125 and 0.1875:
        // three frames, so the lightest is dropped.
        run(&mut app, 3);
        fade_to(&mut app, entity, &run_clip, ms(1000));
        let deeper = blend_slot_of(&app, entity);
        assert_eq!((deeper.frozen_frame_a, deeper.frozen_frame_b), (19, 5));
        assert!((deeper.frozen_mix - 0.3125 / 0.8125).abs() < 1e-5);
    }

    #[test]
    fn freezing_keeps_the_two_heaviest_frames() {
        let frozen = |weighted: Vec<(u32, f32)>| match two_heaviest(weighted) {
            Some(Source::Frozen { frames, mix }) => Some((frames, mix)),
            _ => None,
        };
        assert_eq!(
            frozen(vec![(5, 0.2), (7, 0.5), (9, 0.3)]),
            Some(([7, 9], 0.375))
        );
        assert_eq!(
            frozen(vec![(5, 0.2), (7, 0.5), (5, 0.3)]),
            Some(([5, 7], 0.5)),
            "equal frames add up"
        );
        assert_eq!(frozen(vec![(5, 0.4), (6, 0.0)]), Some(([5, 5], 0.0)));
        assert_eq!(frozen(vec![]), None);
    }

    #[test]
    fn playing_the_current_clip_restarts_it_with_a_fade() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator); // 0.25 s into walk

        fade_to(&mut app, entity, &walk, ms(500));
        let slot = blend_slot_of(&app, entity);
        assert_eq!(animator_of(&app, entity).elapsed(&now(&app)), 0.0);
        assert!(same_cycle(progress(&app, &slot.current), 0.0));
        assert!(same_cycle(progress(&app, &slot.outgoing), 0.375));
    }

    #[test]
    fn switching_clips_on_the_animator_cuts_the_fade() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(1000));
        run(&mut app, 2);

        let next = jump.clone();
        frame_with(&mut app, entity, move |mut animator, _, time| {
            animator.play(next, time);
        });
        assert!(!transitions_of(&app, entity).is_fading());
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    #[test]
    fn a_fade_after_a_cut_in_the_same_frame_starts_from_the_cut_clip() {
        // Mid-fade at weight 0.5, and waiting at weight 1 for a clip that is not loaded.
        for loaded in [true, false] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = if loaded {
                clip(&mut app, 8, 8, true)
            } else {
                app.world()
                    .resource::<Assets<VatAnimationClip>>()
                    .reserve_handle()
            };
            let idle = clip(&mut app, 16, 8, true);
            let jump = clip(&mut app, 24, 8, true);
            let animator = animator(&mut app, &walk);
            let entity = spawn(&mut app, animator);
            fade_to(&mut app, entity, &run_clip, ms(1000));
            run(&mut app, 3);
            // Both calls below land one frame later, at weight 0.5 (or still 1).
            assert_eq!(weight_now(&app, entity), if loaded { 0.625 } else { 1.0 });

            frame_with(
                &mut app,
                entity,
                move |mut animator, mut transitions, time| {
                    animator.play(idle, time);
                    transitions.play(&mut animator, jump, ms(500), time);
                },
            );
            let slot = blend_slot_of(&app, entity);
            assert_eq!(slot.frozen, 0, "loaded: {loaded}");
            assert_eq!(
                slot.outgoing.start_frame, 16,
                "loaded: {loaded}: idle fades out"
            );
            assert!(same_cycle(progress(&app, &slot.outgoing), 0.0));
            assert_eq!(slot.current.start_frame, 24);
            assert_eq!(weight_now(&app, entity), 1.0);
        }
    }

    #[test]
    fn seeking_pausing_and_changing_speed_keep_the_fade() {
        type Change = fn(Mut<VatAnimator>, &Time);
        let changes: [Change; 4] = [
            |mut animator, time| animator.seek(0.5, time),
            |mut animator, time| animator.pause(time),
            |mut animator, time| animator.resume(time),
            |mut animator, time| animator.set_speed(2.0, time),
        ];
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(2000));
        for change in changes {
            frame_with(&mut app, entity, move |animator, _, time| {
                change(animator, time)
            });
            assert!(transitions_of(&app, entity).is_fading());
            assert_fading(&app, entity, true);
        }
    }

    #[test]
    fn pausing_the_animator_pauses_the_whole_fade() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(1000));
        run(&mut app, 2);

        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.pause(time)
        });
        let paused = blend_slot_of(&app, entity);
        let weight = weight_now(&app, entity);
        assert_eq!(weight, 0.625);
        assert_eq!(
            (
                paused.weight_rate,
                paused.outgoing.rate,
                paused.current.rate
            ),
            (0.0, 0.0, 0.0)
        );
        run(&mut app, 3);
        assert_eq!(blend_slot_of(&app, entity), paused);
        assert_eq!(
            transitions_of(&app, entity).outgoing_weight(&now(&app)),
            weight
        );

        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.resume(time)
        });
        let outgoing = progress(&app, &paused.outgoing);
        assert_eq!(weight_now(&app, entity), weight);
        app.update();
        assert!((weight_now(&app, entity) - (weight - 0.125)).abs() < 1e-5);
        let slot = blend_slot_of(&app, entity);
        assert!(same_cycle(progress(&app, &slot.outgoing), outgoing + 0.125));
    }

    #[test]
    fn the_animator_speed_drives_only_its_own_clip() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(1000));
        let before = blend_slot_of(&app, entity);

        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.set_speed(3.0, time)
        });
        let after = blend_slot_of(&app, entity);
        assert_eq!(after.outgoing.rate, before.outgoing.rate);
        assert_eq!(after.current.rate, 3.0);
    }

    #[test]
    fn a_clip_paused_before_the_switch_fades_out_paused() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk).paused();
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(1000));
        app.update();
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.outgoing.rate, 0.0);
        assert!(slot.current.rate > 0.0);
        assert!(weight_now(&app, entity) < 1.0, "the fade runs");
    }

    #[test]
    fn a_fade_waits_for_its_clip_to_load() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let late = app
            .world()
            .resource::<Assets<VatAnimationClip>>()
            .reserve_handle();
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &late, ms(500));
        for _ in 0..3 {
            assert_eq!(weight_now(&app, entity), 1.0);
            assert!(
                blend_slot_of(&app, entity).outgoing.rate > 0.0,
                "walk plays on"
            );
            app.update();
        }

        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .insert(
                &late,
                VatAnimationClip {
                    start_frame: 8,
                    end_frame: 16,
                    frame_rate: 8.0,
                    looping: true,
                },
            )
            .unwrap();
        let mut frames = 0;
        while weight_now(&app, entity) == 1.0 {
            assert!(frames < 3, "the weight never started to fall");
            frames += 1;
            app.update();
        }
        // Started falling one frame ago: a quarter per frame, gone in 0.5 s.
        assert_eq!(weight_now(&app, entity), 0.75);
        run(&mut app, 2);
        assert_eq!(weight_now(&app, entity), 0.25);
        app.update();
        assert!(!transitions_of(&app, entity).is_fading());
        assert_fading(&app, entity, false);
    }

    #[test]
    fn a_fade_from_a_clip_that_is_not_loaded_is_dropped() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let missing = app
            .world()
            .resource::<Assets<VatAnimationClip>>()
            .reserve_handle();
        let animator = animator(&mut app, &missing);
        let entity = spawn(&mut app, animator);

        fade_to(&mut app, entity, &walk, ms(500));
        assert!(!transitions_of(&app, entity).is_fading());
        assert_eq!(animator_of(&app, entity).current_clip(), &walk);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    #[test]
    fn caller_values_reach_the_gpu_finite() {
        let cases = [
            (1.0, Duration::from_nanos(1)),
            (1.0, Duration::MAX),
            (f32::NAN, ms(500)),
            (f32::INFINITY, ms(500)),
        ];
        for (speed, duration) in cases {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let animator = animator(&mut app, &walk).with_speed(speed);
            let entity = spawn(&mut app, animator);
            fade_to(&mut app, entity, &run_clip, duration);
            for _ in 0..3 {
                let weight = transitions_of(&app, entity).outgoing_weight(&now(&app));
                assert!(
                    (0.0..=1.0).contains(&weight),
                    "{speed} {duration:?}: {weight}"
                );
                if has::<MeshMaterial3d<VatBlendMaterial>>(&app, entity) {
                    let slot = blend_slot_of(&app, entity);
                    let floats: [f32; 7] = [
                        slot.current.rate,
                        slot.current.offset,
                        slot.outgoing.rate,
                        slot.outgoing.offset,
                        slot.frozen_mix,
                        slot.weight_rate,
                        slot.weight_offset,
                    ];
                    assert!(
                        floats.iter().all(|f| f.is_finite()),
                        "{speed} {duration:?}: {slot:?}"
                    );
                }
                app.update();
            }
        }
    }

    #[test]
    fn a_fade_stays_continuous_when_the_shader_clock_wraps() {
        let mut app = app();
        app.world_mut()
            .resource_mut::<Time<Virtual>>()
            .set_wrap_period(Duration::from_secs(1));
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk).with_speed(0.5);
        let entity = spawn(&mut app, animator);
        run(&mut app, 3);
        fade_to(&mut app, entity, &run_clip, ms(1000)); // at 0.75 s

        let mut last: Option<(f32, f32)> = None;
        for _ in 0..5 {
            let slot = blend_slot_of(&app, entity);
            let current = (weight_now(&app, entity), progress(&app, &slot.outgoing));
            if let Some((weight, outgoing)) = last {
                assert!(
                    (weight - current.0 - 0.125).abs() < 1e-5,
                    "{weight} -> {}",
                    current.0
                );
                assert!(same_cycle(current.1, outgoing + 0.0625));
            }
            last = Some(current);
            app.update();
        }
        assert!(now(&app).elapsed_secs_wrapped() < 0.5, "the clock wrapped");
    }

    #[test]
    fn repeated_fades_reuse_one_blend_material_and_slot() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(250));
        let blend_buffer = blend_buffer_of(&app, entity);
        run(&mut app, 2);
        let count = |app: &App| {
            (
                app.world().resource::<Assets<VatBlendMaterial>>().len(),
                app.world().resource::<Assets<VatStandardMaterial>>().len(),
                app.world().resource::<Assets<ShaderBuffer>>().len(),
                buffer::<VatBlendInstance>(app, &blend_buffer).len(),
            )
        };
        let before = count(&app);

        for i in 0..50 {
            let clip = if i % 2 == 0 { &walk } else { &run_clip };
            fade_to(&mut app, entity, clip, ms(250));
            run(&mut app, i % 3);
        }
        run(&mut app, 2);
        assert_eq!(count(&app), before);
        assert_eq!(active_fades(&app), 0);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    #[test]
    fn every_way_out_of_a_fade_frees_its_slot_and_tracking() {
        for exit in ["remove transitions", "remove animator", "despawn"] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let animator = animator(&mut app, &walk);
            let material = std_material(&mut app);
            let entity = spawn_on(&mut app, animator.clone(), &material);
            let other = spawn_on(&mut app, animator.clone(), &material);
            fade_to(&mut app, entity, &run_clip, ms(1000));
            fade_to(&mut app, other, &run_clip, ms(1000));
            let (tag, blend_buffer) = (tag_of(&app, entity), blend_buffer_of(&app, entity));

            match exit {
                "remove transitions" => {
                    app.world_mut()
                        .entity_mut(entity)
                        .remove::<VatTransitions>();
                }
                "remove animator" => {
                    app.world_mut().entity_mut(entity).remove::<VatAnimator>();
                }
                _ => app.world_mut().entity_mut(entity).despawn(),
            }
            app.update();
            match exit {
                "remove transitions" => assert_eq!(
                    plain_slot_of(&app, entity),
                    expected_instance(&app, animator_of(&app, entity))
                ),
                "remove animator" => {
                    assert_eq!(plain_slot_of(&app, entity), VatInstanceData::default());
                    assert!(!transitions_of(&app, entity).is_fading());
                }
                _ => {}
            }
            assert_eq!(active_fades(&app), 1, "{exit}");
            assert_eq!(
                buffer::<VatBlendInstance>(&app, &blend_buffer)[tag],
                VatBlendInstance::default(),
                "{exit}"
            );

            let next = spawn_on(&mut app, animator, &material);
            fade_to(&mut app, next, &walk, ms(1000));
            assert_eq!(tag_of(&app, next), tag, "{exit}: the freed slot is reused");
        }
    }

    #[test]
    fn a_blend_material_lives_as_long_as_its_plain_material() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(250));
        run(&mut app, 3);
        assert_fading(&app, entity, false);
        assert_eq!(app.world().resource::<Assets<VatBlendMaterial>>().len(), 1);

        app.world_mut().entity_mut(entity).despawn();
        run(&mut app, 3);
        assert_eq!(
            app.world().resource::<Assets<VatStandardMaterial>>().len(),
            0
        );
        assert_eq!(app.world().resource::<Assets<VatBlendMaterial>>().len(), 0);
    }

    #[test]
    fn a_fade_reaches_every_linked_mesh_and_nothing_else() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let material = std_material(&mut app);
        let root_animator = animator(&mut app, &walk);
        let other_animator = root_animator.clone().with_speed(0.25);
        let root = app
            .world_mut()
            .spawn((root_animator, VatTransitions::new()))
            .id();
        let meshes: Vec<Entity> = (0..3)
            .map(|_| {
                app.world_mut()
                    .spawn((MeshMaterial3d(material.clone()), ChildOf(root)))
                    .id()
            })
            .collect();
        let other = app
            .world_mut()
            .spawn((
                other_animator,
                VatTransitions::new(),
                MeshMaterial3d(material),
            ))
            .id();
        run(&mut app, 3);
        let other_slot = plain_slot_of(&app, other);
        let plain = app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(other)
            .unwrap()
            .0
            .clone();

        fade_to(&mut app, root, &run_clip, ms(1000));
        for &mesh in &meshes {
            let slot = blend_slot_of(&app, mesh);
            assert_eq!(
                slot.current,
                expected_instance(&app, animator_of(&app, root))
            );
            assert_eq!(slot.outgoing.start_frame, 0);
        }
        assert_eq!(plain_slot_of(&app, other), other_slot);
        assert_eq!(
            app.world()
                .get::<MeshMaterial3d<VatStandardMaterial>>(other)
                .unwrap()
                .0,
            plain
        );

        run(&mut app, 8);
        for &mesh in &meshes {
            assert_eq!(
                app.world()
                    .get::<MeshMaterial3d<VatStandardMaterial>>(mesh)
                    .unwrap()
                    .0,
                plain,
                "back on the shared plain material"
            );
        }
        assert_eq!(plain_slot_of(&app, other), other_slot);
    }

    #[test]
    fn idle_and_steadily_fading_frames_change_nothing() {
        #[derive(Resource, Default)]
        struct Touched {
            buffers: bool,
            transitions: usize,
        }
        let mut app = app();
        app.init_resource::<Touched>().add_systems(
            Last,
            |buffers: Res<Assets<ShaderBuffer>>,
             transitions: Query<Ref<VatTransitions>>,
             mut touched: ResMut<Touched>| {
                touched.buffers = buffers.is_changed();
                touched.transitions = transitions.iter().filter(|t| t.is_changed()).count();
            },
        );
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        assert_fading(&app, entity, false);
        assert_eq!(app.world().resource::<Assets<VatBlendMaterial>>().len(), 0);

        fade_to(&mut app, entity, &run_clip, ms(500));
        for _ in 0..2 {
            app.update();
            let touched = app.world().resource::<Touched>();
            assert_eq!(
                (touched.buffers, touched.transitions),
                (false, 0),
                "mid-fade"
            );
        }
        run(&mut app, 3);
        assert_fading(&app, entity, false);
        for _ in 0..2 {
            app.update();
            let touched = app.world().resource::<Touched>();
            assert_eq!((touched.buffers, touched.transitions), (false, 0), "idle");
        }
    }

    #[test]
    fn rebuilding_the_material_of_a_fading_mesh_keeps_one_vat_material() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        let first = app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(entity)
            .unwrap()
            .0
            .clone();
        fade_to(&mut app, entity, &run_clip, ms(1000));
        let fading = blend_slot_of(&app, entity);

        let replacement = std_material(&mut app);
        app.world_mut()
            .entity_mut(entity)
            .insert(MeshMaterial3d(replacement));
        app.update();
        assert!(!has::<MeshMaterial3d<StandardMaterial>>(&app, entity));
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.current, fading.current);
        assert_eq!(slot.outgoing, fading.outgoing);
        assert_eq!(
            (slot.weight_rate, slot.weight_offset),
            (fading.weight_rate, fading.weight_offset)
        );

        run(&mut app, 8);
        let second = &app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(entity)
            .unwrap()
            .0;
        assert_ne!(*second, first, "back on the rebuilt material");
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    #[test]
    fn fade_systems_are_ordered_against_every_system_sharing_their_data() {
        let app = app();
        let schedule = app.world().resource::<Schedules>().get(PostUpdate).unwrap();
        // System names need Bevy's `debug` feature, so the plugin's systems are known by type.
        let ours = vat_system_types(&app);
        let types: HashMap<_, _> = schedule
            .systems()
            .unwrap()
            .map(|(key, system)| (key, system.system_type()))
            .collect();
        let unordered = schedule
            .graph()
            .conflicting_systems()
            .0
            .iter()
            .filter(|(a, b, _)| [a, b].iter().any(|key| ours.contains(&types[*key])))
            .count();
        assert_eq!(
            unordered, 0,
            "systems conflicting with the plugin's are unordered"
        );
    }

    #[test]
    fn vat_systems_holds_exactly_the_plugin_post_update_systems() {
        let app = app();
        let mut in_set = vat_system_types(&app);
        let mut expected = vec![
            update_instance_data.system_type_id(),
            track_clip_finish.system_type_id(),
            sync_transitions.system_type_id(),
            swap_materials.system_type_id(),
            ApplyDeferred.system_type_id(),
            update_blend_slots.system_type_id(),
        ];
        in_set.sort_unstable();
        expected.sort_unstable();
        assert_eq!(in_set, expected);
    }

    #[derive(Resource, Default)]
    struct PostUpdateFade(Option<(Handle<VatAnimationClip>, Duration)>);

    /// Fades every animator as `PostUpdateFade` asks, from `PostUpdate`.
    fn fade_in_post_update(
        mut fade: ResMut<PostUpdateFade>,
        time: Res<Time>,
        mut query: Query<(&mut VatAnimator, &mut VatTransitions)>,
    ) {
        if let Some((clip, duration)) = fade.0.take() {
            for (mut animator, mut transitions) in &mut query {
                transitions.play(&mut animator, clip.clone(), duration, &time);
            }
        }
    }

    /// `app()` with `fade_in_post_update` ordered before or after `VatSystems`.
    fn post_update_app(before: bool) -> App {
        let mut app = app();
        app.init_resource::<PostUpdateFade>();
        if before {
            app.add_systems(PostUpdate, fade_in_post_update.before(VatSystems));
        } else {
            app.add_systems(PostUpdate, fade_in_post_update.after(VatSystems));
        }
        app
    }

    /// The pose a mesh shows this frame, from whichever material it is on.
    fn shown(app: &App, mesh: Entity) -> f32 {
        let t = now(app).elapsed_secs_wrapped();
        if has::<MeshMaterial3d<VatBlendMaterial>>(app, mesh) {
            pose(&blend_slot_of(app, mesh), t)
        } else {
            let (a, b, mix) = sample_frames(&plain_slot_of(app, mesh), t);
            a as f32 * (1.0 - mix) + b as f32 * mix
        }
    }

    /// Still poses: walk at frame 4.5, run at frame 17 and jump at frame 33.
    fn still_clips(app: &mut App) -> [Handle<VatAnimationClip>; 3] {
        [0, 16, 32].map(|start| clip(app, start, 8, false))
    }

    #[test]
    fn a_fade_started_in_post_update_before_vat_systems_shows_from_the_call() {
        for interrupt in [false, true] {
            let mut app = post_update_app(true);
            let [walk, run_clip, jump] = still_clips(&mut app);
            let animator = animator(&mut app, &walk).with_speed(0.0).with_elapsed(0.5);
            let entity = spawn(&mut app, animator);
            let next = if interrupt {
                fade_to(&mut app, entity, &run_clip, ms(1000));
                frame_with(&mut app, entity, |mut animator, _, time| {
                    animator.pause(time)
                });
                jump
            } else {
                run_clip
            };
            let before = shown(&app, entity);

            app.world_mut().resource_mut::<PostUpdateFade>().0 = Some((next, ms(1000)));
            app.update();
            assert_eq!(weight_now(&app, entity), 1.0, "interrupt: {interrupt}");
            assert_eq!(blend_slot_of(&app, entity).frozen, interrupt as u32);
            // A frozen pose is exact up to half a frame per clip.
            let call_frame = shown(&app, entity);
            assert!(
                (call_frame - before).abs() < 1.0,
                "interrupt: {interrupt}: the pose jumps from {before} to {call_frame}"
            );
        }
    }

    #[test]
    fn a_fade_started_in_post_update_after_vat_systems_shows_from_the_next_frame() {
        for interrupt in [false, true] {
            let mut app = post_update_app(false);
            let [walk, run_clip, jump] = still_clips(&mut app);
            let animator = animator(&mut app, &walk).with_speed(0.0).with_elapsed(0.5);
            let entity = spawn(&mut app, animator);
            let (next, next_pose) = if interrupt {
                fade_to(&mut app, entity, &run_clip, ms(1000));
                frame_with(&mut app, entity, |mut animator, _, time| {
                    animator.pause(time)
                });
                (jump, 33.0)
            } else {
                (run_clip, 17.0)
            };
            let before = shown(&app, entity);
            let was_fading = has::<MeshMaterial3d<VatBlendMaterial>>(&app, entity);

            app.world_mut().resource_mut::<PostUpdateFade>().0 = Some((next, ms(1000)));
            app.update();
            assert_eq!(
                has::<MeshMaterial3d<VatBlendMaterial>>(&app, entity),
                was_fading,
                "interrupt: {interrupt}: the frame of the call keeps its material"
            );
            assert_eq!(shown(&app, entity), before, "interrupt: {interrupt}");

            app.update();
            let weight = weight_now(&app, entity);
            assert_eq!(
                weight, 0.875,
                "interrupt: {interrupt}: the fade began a frame ago"
            );
            assert_eq!(blend_slot_of(&app, entity).frozen, interrupt as u32);
            let expected = before * weight + next_pose * (1.0 - weight);
            let next_frame = shown(&app, entity);
            assert!(
                (next_frame - expected).abs() < 1.0,
                "interrupt: {interrupt}: {next_frame} is not the fade's {expected}"
            );
        }
    }

    #[test]
    fn frame_selection_matches_the_shader_conventions() {
        let data = |looping: bool, rate: f32, offset: f32| VatInstanceData {
            start_frame: 10,
            frame_count: 4,
            rate,
            offset,
            looping: looping as u32,
        };
        // Looping: the first pose is stored at `end` (14), then frames 11..=13 follow.
        assert_eq!(sample_frames(&data(true, 0.0, 0.0), 0.0), (14, 11, 0.0));
        assert_eq!(sample_frames(&data(true, 0.0, 0.25), 0.0), (11, 12, 0.0));
        assert_eq!(sample_frames(&data(true, 0.0, 0.375), 0.0), (11, 12, 0.5));
        assert_eq!(sample_frames(&data(true, 0.0, 0.875), 0.0), (13, 14, 0.5));
        assert_eq!(sample_frames(&data(true, 0.0, 2.25), 0.0), (11, 12, 0.0));
        assert_eq!(
            sample_frames(&data(true, 0.0, -0.25), 0.0),
            (13, 14, 0.0),
            "whole cycles wrap backwards too"
        );
        assert_eq!(sample_frames(&data(true, 0.5, 0.125), 0.5), (11, 12, 0.5));
        // Once: the clip's own frames 11..=14 over progress 0..=1, holding the ends outside it.
        assert_eq!(sample_frames(&data(false, 0.0, 0.0), 0.0), (11, 12, 0.0));
        assert_eq!(sample_frames(&data(false, 0.0, 0.5), 0.0), (12, 13, 0.5));
        assert_eq!(sample_frames(&data(false, 0.0, 1.0), 0.0), (14, 14, 0.0));
        assert_eq!(sample_frames(&data(false, 0.0, 7.0), 0.0), (14, 14, 0.0));
        assert_eq!(sample_frames(&data(false, 0.0, -1.0), 0.0), (11, 12, 0.0));
        // No clip: `start_frame`, still.
        let still = VatInstanceData {
            start_frame: 3,
            ..default()
        };
        assert_eq!(sample_frames(&still, 9.0), (3, 3, 0.0));
    }

    #[test]
    fn only_vat_pipelines_compiled_with_vat_blend_are_waited_for() {
        let descriptor =
            |shader: &Handle<Shader>, defs: &[&'static str]| RenderPipelineDescriptor {
                vertex: VertexState {
                    shader: shader.clone(),
                    shader_defs: defs.iter().map(|&def| def.into()).collect(),
                    ..default()
                },
                ..default()
            };
        let other = Handle::<Shader>::default();
        assert!(is_blend_pipeline(&descriptor(
            &OPENVAT_SHADER_HANDLE,
            &["VERTEX_UVS", "VAT_BLEND"]
        )));
        assert!(
            is_blend_pipeline(&descriptor(&OPENVAT_PREPASS_SHADER_HANDLE, &["VAT_BLEND"])),
            "prepass and shadow pipelines"
        );
        assert!(
            !is_blend_pipeline(&descriptor(&OPENVAT_SHADER_HANDLE, &["VERTEX_UVS"])),
            "plain VAT pipeline"
        );
        assert!(
            !is_blend_pipeline(&descriptor(&other, &["VAT_BLEND"])),
            "another shader with the same def"
        );
        assert!(!is_blend_pipeline(&descriptor(&other, &[])));
    }

    #[test]
    fn pipeline_compilation_waits_by_default_and_reaches_the_render_world() {
        assert_eq!(
            *test_app().world().resource::<VatPipelineCompilation>(),
            VatPipelineCompilation::Blocking
        );

        // A render sub-app without a GPU: extraction runs, the render schedule does not.
        let mut app = App::new();
        app.add_plugins((
            ExtractPlugin::<RenderApp>::new(
                |_, _| {},
                Render::base_schedule,
                Render.intern(),
                RenderSystems::ExtractCommands.intern(),
                RenderSystems::PostCleanup.intern(),
            ),
            pipeline_compilation,
        ));
        let extracted = |app: &mut App| {
            app.update();
            let render = app.sub_app_mut(RenderApp).world_mut();
            // What `RenderSystems::ExtractCommands` does first in the render schedule.
            render.resource_scope(|render, mut schedules: Mut<Schedules>| {
                schedules
                    .get_mut(ExtractSchedule)
                    .unwrap()
                    .apply_deferred(render);
            });
            *render.resource::<VatPipelineCompilation>()
        };
        assert_eq!(extracted(&mut app), VatPipelineCompilation::Blocking);
        app.insert_resource(VatPipelineCompilation::Async);
        assert_eq!(extracted(&mut app), VatPipelineCompilation::Async);
    }

    #[test]
    fn public_types_are_registered_for_reflection_like_the_animator() {
        let app = test_app();
        let registry = app.world().resource::<AppTypeRegistry>().read();
        // Registered by Bevy's `reflect_auto_register`; the crate registers no type by hand.
        for (name, id) in [
            ("VatAnimator", TypeId::of::<VatAnimator>()),
            ("VatTransitions", TypeId::of::<VatTransitions>()),
            (
                "VatPipelineCompilation",
                TypeId::of::<VatPipelineCompilation>(),
            ),
        ] {
            assert!(registry.contains(id), "{name} is not registered");
        }
    }

    #[test]
    fn removing_the_outgoing_clip_ends_the_fade() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let (root, mesh) = root_with_mesh(&mut app, &walk);
        fade_to(&mut app, root, &run_clip, ms(1000));
        run(&mut app, 1);

        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .remove(&walk);
        // Asset events reach the fade systems a frame later, as for a clip that loads.
        run(&mut app, 2);
        assert!(!transitions_of(&app, root).is_fading());
        assert_eq!(active_fades(&app), 0);
        assert_eq!(
            plain_slot_of(&app, mesh),
            expected_instance(&app, animator_of(&app, root))
        );

        // A mesh added afterwards shows the same pose.
        let material = std_material(&mut app);
        let late = app
            .world_mut()
            .spawn((MeshMaterial3d(material), ChildOf(root)))
            .id();
        run(&mut app, 2);
        assert_eq!(plain_slot_of(&app, late), plain_slot_of(&app, mesh));
    }

    #[test]
    fn a_copy_of_a_fading_mesh_uses_the_material_its_own_link_calls_for() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let (root, mesh) = root_with_mesh(&mut app, &walk);
        fade_to(&mut app, root, &run_clip, ms(500));
        // Copies are not linked; the second one also comes without its way back.
        let copies = [
            app.world_mut().entity_mut(mesh).clone_and_spawn(),
            app.world_mut()
                .entity_mut(mesh)
                .clone_and_spawn_with_opt_out(|builder| {
                    builder.deny::<FadingFrom>();
                }),
        ];
        app.update();
        for copy in copies {
            assert_eq!(plain_slot_of(&app, copy), VatInstanceData::default());
            app.world_mut().entity_mut(copy).insert(VatAnimatorOf(root));
        }

        app.update();
        assert!(transitions_of(&app, root).is_fading());
        for copy in copies {
            assert_eq!(blend_slot_of(&app, copy), blend_slot_of(&app, mesh));
        }

        run(&mut app, 4);
        assert!(!transitions_of(&app, root).is_fading());
        let other_animator = animator(&mut app, &walk).with_speed(0.5);
        let other = app.world_mut().spawn(other_animator).id();
        for copy in copies {
            assert_eq!(plain_slot_of(&app, copy), plain_slot_of(&app, mesh));
            app.world_mut()
                .entity_mut(copy)
                .insert(VatAnimatorOf(other));
        }
        run(&mut app, 2);
        for copy in copies {
            assert_eq!(
                plain_slot_of(&app, copy),
                expected_instance(&app, animator_of(&app, other))
            );
        }
    }

    #[test]
    fn a_copy_of_a_fading_animator_fades_on_its_own_and_returns_to_its_plain_material() {
        for keep_way_back in [true, false] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let animator = animator(&mut app, &walk);
            let entity = spawn(&mut app, animator);
            fade_to(&mut app, entity, &run_clip, ms(500));
            let copy = app
                .world_mut()
                .entity_mut(entity)
                .clone_and_spawn_with_opt_out(move |builder| {
                    if !keep_way_back {
                        builder.deny::<FadingFrom>();
                    }
                });

            app.update();
            assert!(transitions_of(&app, copy).is_fading());
            assert_eq!(blend_slot_of(&app, copy), blend_slot_of(&app, entity));
            // The copy alone keeps the plain material alive now.
            app.world_mut().entity_mut(entity).despawn();
            run(&mut app, 4);
            assert!(!transitions_of(&app, copy).is_fading());
            assert_eq!(
                plain_slot_of(&app, copy),
                expected_instance(&app, animator_of(&app, copy)),
                "keep_way_back: {keep_way_back}"
            );
        }
    }

    #[test]
    fn an_animator_removed_and_inserted_again_does_not_pass_on_its_fade() {
        #[derive(Resource, Default)]
        struct RemoveInLast(Option<Entity>);
        for in_last in [true, false] {
            let mut app = app();
            app.init_resource::<RemoveInLast>().add_systems(
                Last,
                |mut target: ResMut<RemoveInLast>, mut commands: Commands| {
                    if let Some(entity) = target.0.take() {
                        commands.entity(entity).remove::<VatAnimator>();
                    }
                },
            );
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let (root, mesh) = root_with_mesh(&mut app, &walk);
            fade_to(&mut app, root, &run_clip, ms(1000));
            if in_last {
                // After this frame's `PostUpdate` has run.
                app.world_mut().resource_mut::<RemoveInLast>().0 = Some(root);
                app.update();
            } else {
                app.world_mut().entity_mut(root).remove::<VatAnimator>();
            }
            let fresh = animator(&mut app, &run_clip);
            app.world_mut().entity_mut(root).insert(fresh);

            app.update();
            assert!(
                !transitions_of(&app, root).is_fading(),
                "removed in Last: {in_last}"
            );
            assert_eq!(
                plain_slot_of(&app, mesh),
                expected_instance(&app, animator_of(&app, root))
            );
        }
    }

    #[test]
    fn a_fade_started_on_a_new_animator_before_the_old_one_is_seen_removed_survives() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let (root, mesh) = root_with_mesh(&mut app, &walk);
        fade_to(&mut app, root, &run_clip, ms(1000));
        app.world_mut().entity_mut(root).remove::<VatAnimator>();
        let fresh = animator(&mut app, &run_clip);
        app.world_mut().entity_mut(root).insert(fresh);

        fade_to(&mut app, root, &jump, ms(1000));
        assert!(transitions_of(&app, root).is_fading());
        let slot = blend_slot_of(&app, mesh);
        assert_eq!(slot.frozen, 0);
        assert_eq!(
            slot.outgoing.start_frame, 8,
            "the new animator's clip fades out"
        );
        assert!(same_cycle(progress(&app, &slot.outgoing), 0.125));
        assert_eq!(slot.current.start_frame, 16);
    }

    #[test]
    fn freezing_holds_the_frame_shown_for_a_layer_with_a_non_finite_speed() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(1000));
        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.set_speed(f32::NAN, time)
        });
        run(&mut app, 1);
        let live = blend_slot_of(&app, entity);
        assert_eq!(live.current.rate, 0.0, "sent as a still pose");
        let (shown, _, _) = sample_frames(&live.current, now(&app).elapsed_secs_wrapped());

        fade_to(&mut app, entity, &jump, ms(1000));
        let frozen = blend_slot_of(&app, entity);
        assert_eq!(frozen.frozen, 1);
        assert!(
            [frozen.frozen_frame_a, frozen.frozen_frame_b].contains(&shown),
            "frame {shown} was shown, but frames {} and {} are frozen",
            frozen.frozen_frame_a,
            frozen.frozen_frame_b
        );
    }

    /// A xorshift generator, so every random scenario is the same on every run.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Edits for the random scenarios, skipped when their entity lost its animator or transitions.
    #[derive(Resource, Default)]
    struct RandomEdits(Vec<(Entity, Edit)>);

    fn apply_random_edits(
        mut edits: ResMut<RandomEdits>,
        time: Res<Time>,
        mut query: Query<(&mut VatAnimator, &mut VatTransitions)>,
    ) {
        for (entity, edit) in edits.0.drain(..) {
            if let Ok((animator, transitions)) = query.get_mut(entity) {
                edit(animator, transitions, &time);
            }
        }
    }

    /// Checks the material, slot and tracking bookkeeping at the end of a frame.
    fn check_bookkeeping(app: &mut App) -> Result<(), String> {
        let meshes: Vec<_> = app
            .world_mut()
            .query::<(
                Entity,
                Option<&MeshMaterial3d<VatStandardMaterial>>,
                Option<&MeshMaterial3d<VatBlendMaterial>>,
                Option<&MeshTag>,
                Has<VatAnimator>,
                Option<&VatAnimatorOf>,
            )>()
            .iter(app.world())
            .map(|(entity, plain, blend, tag, own, link)| {
                let plain = plain.map(|plain| plain.0.clone());
                let blend = blend.map(|blend| blend.0.clone());
                (
                    entity,
                    plain,
                    blend,
                    tag.map(|tag| tag.value),
                    own,
                    link.map(|l| l.0),
                )
            })
            .collect();
        let animators: Vec<Entity> = app
            .world_mut()
            .query_filtered::<Entity, With<VatAnimator>>()
            .iter(app.world())
            .collect();
        let world = app.world();
        let time = *world.resource::<Time>();
        let wrap_base = time.elapsed_secs_f64() - time.elapsed_secs_wrapped_f64();
        let clips = world.resource::<Assets<VatAnimationClip>>();
        let buffers = world.resource::<Assets<ShaderBuffer>>();
        let plain_materials = world.resource::<Assets<VatStandardMaterial>>();
        let blend_materials = world.resource::<Assets<VatBlendMaterial>>();
        let mut taken: HashMap<AssetId<ShaderBuffer>, Vec<u32>> = HashMap::new();
        for (entity, plain, blend, tag, own, link) in meshes {
            let source = if own { Some(entity) } else { link };
            let animator = source.and_then(|source| world.get::<VatAnimator>(source));
            let fade = source
                .and_then(|source| world.get::<VatTransitions>(source))
                .and_then(|transitions| transitions.fade.as_ref())
                .filter(|_| animator.is_some());
            let (buffer, slot_ok) = match (plain, blend) {
                (None, None) => continue,
                (Some(_), Some(_)) => return Err(format!("{entity} has both VAT materials")),
                (Some(_), None) if fade.is_some() => {
                    return Err(format!("{entity} is on its plain material while fading"));
                }
                (None, Some(_)) if fade.is_none() => {
                    return Err(format!("{entity} is on the blend material without a fade"));
                }
                (Some(plain), None) => {
                    let buffer = &plain_materials.get(&plain).unwrap().extension.instance;
                    let want = animator
                        .and_then(|a| clips.get(a.current_clip()).map(|c| (a, c)))
                        .map(|(animator, clip)| animator.instance_data(clip, wrap_base))
                        .unwrap_or_default();
                    let got = buffers.get(buffer).unwrap().cast_slice::<VatInstanceData>();
                    let got = tag.and_then(|tag| got.unwrap().get(tag as usize).copied());
                    (buffer.id(), got == Some(want))
                }
                (None, Some(blend)) => {
                    let buffer = &blend_materials.get(&blend).unwrap().extension.instance;
                    let want = blend_slot(animator.unwrap(), fade, clips, wrap_base);
                    let got = buffers
                        .get(buffer)
                        .unwrap()
                        .cast_slice::<VatBlendInstance>();
                    let got = tag.and_then(|tag| got.unwrap().get(tag as usize).copied());
                    (buffer.id(), got == Some(want))
                }
            };
            if !slot_ok {
                return Err(format!("{entity}'s slot {tag:?} does not hold its data"));
            }
            let slots = taken.entry(buffer).or_default();
            if slots.contains(&tag.unwrap()) {
                return Err(format!("slot {tag:?} of one buffer is used twice"));
            }
            slots.push(tag.unwrap());
        }
        let instances = plain_materials.iter().map(|(_, m)| &m.extension.instance);
        for buffer in instances {
            let slots = buffers.get(buffer).unwrap().cast_slice::<VatInstanceData>();
            for (slot, data) in slots.unwrap().iter().enumerate() {
                let used = taken
                    .get(&buffer.id())
                    .is_some_and(|t| t.contains(&(slot as u32)));
                if !used && *data != default() {
                    return Err(format!("free plain slot {slot} holds {data:?}"));
                }
            }
        }
        for buffer in blend_materials.iter().map(|(_, m)| &m.extension.instance) {
            let slots = buffers
                .get(buffer)
                .unwrap()
                .cast_slice::<VatBlendInstance>();
            for (slot, data) in slots.unwrap().iter().enumerate() {
                let used = taken
                    .get(&buffer.id())
                    .is_some_and(|t| t.contains(&(slot as u32)));
                if !used && *data != default() {
                    return Err(format!("free blend slot {slot} holds {data:?}"));
                }
            }
        }
        let active = &world.resource::<ActiveFades>().0;
        let fading = |entity| {
            world.get::<VatAnimator>(entity).is_some()
                && world
                    .get::<VatTransitions>(entity)
                    .is_some_and(VatTransitions::is_fading)
        };
        if let Some(entity) = active.keys().find(|entity| !fading(**entity)) {
            return Err(format!("{entity} is tracked without a fade"));
        }
        if let Some(entity) = animators
            .into_iter()
            .find(|entity| fading(*entity) && !active.contains_key(entity))
        {
            return Err(format!("{entity} fades untracked"));
        }
        Ok(())
    }

    /// Runs `steps` steps of random edits, each followed by one to three checked frames.
    fn random_scenario(seed: u64, steps: usize) -> Result<(), String> {
        let mut rng = Rng(seed);
        let mut app = app();
        if seed.is_multiple_of(2) {
            app.world_mut()
                .resource_mut::<Time<Virtual>>()
                .set_wrap_period(Duration::from_millis(1375));
        }
        app.init_resource::<RandomEdits>()
            .add_systems(Update, apply_random_edits);
        let clips: Vec<_> = (0..4)
            .map(|i| clip(&mut app, i * 8, 8, i % 2 == 0))
            .collect();
        let base = animator(&mut app, &clips[0]);
        // Shared by several animators.
        let materials = [std_material(&mut app), std_material(&mut app)];
        let mut roots = Vec::new();
        let mut meshes = Vec::new();
        for i in 0..3 {
            let root = app
                .world_mut()
                .spawn((base.clone(), VatTransitions::new()))
                .id();
            roots.push(root);
            for j in 0..2 {
                let material = MeshMaterial3d(materials[(i + j) % 2].clone());
                meshes.push(app.world_mut().spawn((material, ChildOf(root))).id());
            }
        }
        // An animator that is its own mesh.
        let own = app
            .world_mut()
            .spawn((
                base.clone(),
                VatTransitions::new(),
                MeshMaterial3d(materials[0].clone()),
            ))
            .id();
        roots.push(own);
        run(&mut app, 2);

        for step in 0..steps {
            for _ in 0..1 + rng.below(3) {
                let root = roots[rng.below(roots.len())];
                let clip = clips[rng.below(clips.len())].clone();
                let duration = ms([0, 125, 250, 500, 1000][rng.below(5)]);
                let edit: Option<Edit> = match rng.below(16) {
                    // Fades, and so interruptions, are the most frequent.
                    0..=5 => Some(Box::new(move |mut animator, mut transitions, time| {
                        transitions.play(&mut animator, clip, duration, time)
                    })),
                    6 => Some(Box::new(move |mut animator, _, time| {
                        animator.play(clip, time)
                    })),
                    7 => Some(Box::new(|mut animator, _, time| {
                        if animator.is_playing() {
                            animator.pause(time)
                        } else {
                            animator.resume(time)
                        }
                    })),
                    8 => Some(Box::new(|mut animator, _, time| {
                        animator.set_speed(-1.5, time)
                    })),
                    9 => Some(Box::new(|mut animator, _, time| animator.seek(0.3, time))),
                    10 => {
                        if root != own && app.world().get_entity(root).is_ok() {
                            let material = MeshMaterial3d(materials[rng.below(2)].clone());
                            meshes.push(app.world_mut().spawn((material, ChildOf(root))).id());
                        }
                        None
                    }
                    11 => {
                        if !meshes.is_empty() {
                            let mesh = meshes.swap_remove(rng.below(meshes.len()));
                            app.world_mut().entity_mut(mesh).despawn();
                        }
                        None
                    }
                    12 => {
                        let mut entity = app.world_mut().entity_mut(root);
                        if entity.contains::<VatTransitions>() {
                            entity.remove::<VatTransitions>();
                        } else {
                            entity.insert(VatTransitions::new());
                        }
                        None
                    }
                    13 => {
                        let mut entity = app.world_mut().entity_mut(root);
                        if entity.contains::<VatAnimator>() {
                            entity.remove::<VatAnimator>();
                        } else {
                            entity.insert(base.clone());
                        }
                        None
                    }
                    14 => {
                        if !meshes.is_empty() {
                            let mesh = meshes[rng.below(meshes.len())];
                            let target = roots[rng.below(roots.len())];
                            app.world_mut()
                                .entity_mut(mesh)
                                .insert(VatAnimatorOf(target));
                        }
                        None
                    }
                    _ => {
                        if !meshes.is_empty() {
                            let mesh = meshes[rng.below(meshes.len())];
                            let material = MeshMaterial3d(materials[rng.below(2)].clone());
                            app.world_mut().entity_mut(mesh).insert(material);
                        }
                        None
                    }
                };
                if let Some(edit) = edit {
                    app.world_mut()
                        .resource_mut::<RandomEdits>()
                        .0
                        .push((root, edit));
                }
            }
            for frame in 0..1 + rng.below(3) {
                app.update();
                check_bookkeeping(&mut app)
                    .map_err(|error| format!("seed {seed}, step {step}, frame {frame}: {error}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn random_scenarios_keep_materials_slots_and_tracking_consistent() {
        for seed in 1..=24 {
            if let Err(error) = random_scenario(seed * 7919 + 13, 50) {
                panic!("{error}");
            }
        }
    }

    #[test]
    fn a_one_shot_fades_back_to_its_loop_from_its_finish_event() {
        #[derive(Resource)]
        struct Back(Handle<VatAnimationClip>);
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let attack = clip(&mut app, 8, 4, false); // 0.5 s
        app.insert_resource(Back(walk.clone())).add_observer(
            |finished: On<VatClipFinished>,
             back: Res<Back>,
             time: Res<Time>,
             mut query: Query<(&mut VatAnimator, &mut VatTransitions)>| {
                let (mut animator, mut transitions) = query.get_mut(finished.entity).unwrap();
                transitions.play(&mut animator, back.0.clone(), ms(500), &time);
            },
        );
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        run(&mut app, 3);
        let events = |app: &App| app.world().resource::<Finished>().0.clone();

        for round in 0..2 {
            fade_to(&mut app, entity, &attack, ms(250));
            if round == 1 {
                assert_eq!(
                    blend_slot_of(&app, entity).frozen,
                    1,
                    "it interrupts the fade back"
                );
            }
            run(&mut app, 3);
            assert_eq!(events(&app).len(), round, "the one-shot is still playing");
            app.update();
            assert_eq!(
                events(&app).len(),
                round + 1,
                "the one-shot ended this frame"
            );
            assert_eq!(animator_of(&app, entity).current_clip(), &walk);
            assert_eq!(
                transitions_of(&app, entity).outgoing_weight(&now(&app)),
                1.0,
                "the fade back starts in the frame of the event"
            );
            app.update();
            let slot = blend_slot_of(&app, entity);
            assert_eq!(slot.outgoing.start_frame, 8, "the one-shot fades out");
            assert_eq!(slot.current.start_frame, 0);
            // The next one-shot interrupts this fade back; after the last, it runs to its end.
        }
        run(&mut app, 12);
        assert!(!transitions_of(&app, entity).is_fading());
        assert_eq!(events(&app), [attack.clone(), attack]);
    }

    #[test]
    fn a_crowd_on_one_material_fades_each_member_on_its_own() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let material = std_material(&mut app);
        // (first frame, fade duration) per member.
        let plan = [(0, 250), (1, 500), (1, 125), (3, 375), (4, 1000), (6, 250)];
        let members: Vec<Entity> = (0..plan.len())
            .map(|i| {
                let animator = animator(&mut app, &walk).with_speed(0.5 + 0.25 * i as f32);
                let mesh = MeshMaterial3d(material.clone());
                app.world_mut()
                    .spawn((animator, VatTransitions::new(), mesh))
                    .id()
            })
            .collect();
        run(&mut app, 2);

        let (mut peak, mut blend_buffer) = (0usize, None);
        for frame in 0..16 {
            for (&member, &(start, duration)) in members.iter().zip(&plan) {
                if start == frame {
                    let clip = run_clip.clone();
                    let edit: Edit = Box::new(move |mut animator, mut transitions, time| {
                        transitions.play(&mut animator, clip, ms(duration), time)
                    });
                    app.world_mut()
                        .resource_mut::<Edits>()
                        .0
                        .push((member, edit));
                }
            }
            app.update();
            let mut fading = 0;
            for &member in &members {
                let transitions = transitions_of(&app, member);
                if transitions.is_fading() {
                    fading += 1;
                    let slot = blend_slot_of(&app, member);
                    assert_eq!(
                        slot.current,
                        expected_instance(&app, animator_of(&app, member))
                    );
                    let weight = transitions.outgoing_weight(&now(&app));
                    assert!(
                        (weight_now(&app, member) - weight).abs() < 1e-5,
                        "frame {frame}"
                    );
                    blend_buffer = Some(blend_buffer_of(&app, member));
                } else {
                    assert_eq!(
                        plain_slot_of(&app, member),
                        expected_instance(&app, animator_of(&app, member)),
                        "frame {frame}"
                    );
                }
            }
            peak = peak.max(fading);
            if let Some(blend_buffer) = &blend_buffer {
                let len = buffer::<VatBlendInstance>(&app, blend_buffer).len();
                assert!(
                    len <= peak.max(1).next_power_of_two(),
                    "frame {frame}: {len}"
                );
            }
        }
        assert!(
            peak > 1 && peak < members.len(),
            "only part of the crowd fades at once"
        );
        for &member in &members {
            assert_fading(&app, member, false);
        }
        assert_eq!(active_fades(&app), 0);
    }

    #[test]
    fn meshes_of_a_scene_root_join_and_leave_its_fade() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let (root, first) = root_with_mesh(&mut app, &walk);
        let material = std_material(&mut app);
        let second = app
            .world_mut()
            .spawn((MeshMaterial3d(material.clone()), ChildOf(root)))
            .id();
        run(&mut app, 2);
        fade_to(&mut app, root, &run_clip, ms(1000));
        app.update();

        // A mesh added mid-fade is on the blend material from its first VAT frame on.
        let late = app
            .world_mut()
            .spawn((MeshMaterial3d(material), ChildOf(root)))
            .id();
        let mut frames = 0;
        while !has::<MeshMaterial3d<VatStandardMaterial>>(&app, late)
            && !has::<MeshMaterial3d<VatBlendMaterial>>(&app, late)
        {
            assert!(frames < 3, "the mesh never got a VAT material");
            frames += 1;
            app.update();
        }
        assert_eq!(blend_slot_of(&app, late), blend_slot_of(&app, first));

        // A mesh despawned mid-fade frees its slot.
        let (tag, freed) = (tag_of(&app, second), blend_buffer_of(&app, second));
        app.world_mut().entity_mut(second).despawn();
        app.update();
        assert_eq!(buffer::<VatBlendInstance>(&app, &freed)[tag], default());
        assert_eq!(blend_slot_of(&app, late), blend_slot_of(&app, first));

        // Despawning the root takes its meshes, slots and tracking along.
        let slots = [first, late].map(|mesh| (tag_of(&app, mesh), blend_buffer_of(&app, mesh)));
        app.world_mut().entity_mut(root).despawn();
        app.update();
        assert!(app.world().get_entity(first).is_err() && app.world().get_entity(late).is_err());
        for (tag, buffer_handle) in &slots {
            assert_eq!(
                buffer::<VatBlendInstance>(&app, buffer_handle)[*tag],
                default()
            );
        }
        assert_eq!(active_fades(&app), 0);
        run(&mut app, 3);
        let world = app.world();
        assert_eq!(world.resource::<Assets<VatBlendMaterial>>().len(), 0);
        assert_eq!(world.resource::<Assets<VatStandardMaterial>>().len(), 0);
    }

    #[test]
    fn slot_layout_matches_the_shader() {
        // No padding in WGSL's layout, so it matches the Rust struct byte for byte.
        assert_eq!(
            VatBlendInstance::min_size().get(),
            size_of::<VatBlendInstance>() as u64
        );
        assert_eq!(size_of::<VatBlendInstance>(), 64);
    }
}
