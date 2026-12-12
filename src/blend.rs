use core::time::Duration;

use bevy::{
    ecs::{entity::EntityHashMap, query::QueryData},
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

/// Crossfades between clips, and mixes a second clip over the animator's at a held weight.
///
/// Every [`VatAnimator`] comes with one (for a scene, on the root): it is a required component of
/// the animator, also in a `World` without the plugin. Query it together with the animator through [`VatPlayback`]. Removing it from an
/// entity ends its fade or blend, and the animator cannot fade until one is added again.
///
/// [`play`](Self::play) switches clips: every mesh the animator drives shows the pose being faded
/// out mixed over the animator's own pose, with a weight that falls linearly from 1 to 0. Pausing
/// the animator pauses the whole fade. Switching clips with [`VatAnimator::play`] directly cuts
/// the fade.
///
/// [`blend`](Self::blend) mixes another clip over the animator's and holds its weight, for
/// example walk at 70% and run at 30%. Calling it again with the same clip only moves the weight.
/// The blend stays, at weight 0 too, until [`stop_blend`](Self::stop_blend), `play` (which fades
/// out of the blended pose) or the removal of this component or the animator; switching clips
/// with [`VatAnimator::play`] keeps it. A blended clip that is not loaded shows nothing until it
/// is.
///
/// A mesh shows at most two poses, so a fade and a blend replace each other. Meshes of an animator
/// with neither are drawn exactly as without this component.
#[derive(Component, Default, Debug, Clone, Reflect)]
#[reflect(Component, Default)]
pub struct VatTransitions {
    /// Boxed, so the many animators with neither a fade nor a blend carry a pointer only. Not
    /// reflected: it is runtime state, holding copies of animators.
    #[reflect(ignore)]
    fade: Option<Box<Fade>>,
    /// Whether `ActiveFades` may hold this entity, so those without a fade skip it for free.
    #[reflect(ignore)]
    tracked: bool,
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
    /// finishes. Interrupting a fade starts the new one from the pose on screen, frozen. A blend
    /// ends: the fade starts from the blended pose, frozen if it mixes two clips. When the weight
    /// reaches 0, [`VatTransitionFinished`] is triggered; a fade cut short before is not reported.
    ///
    /// Call it before [`VatSystems`], for example in `Update`, for the fade to show this frame.
    /// Called from a [`VatClipFinished`] or [`VatTransitionFinished`] observer, it shows from the
    /// next frame: both events are triggered after the frame's GPU data is written.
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
            let mut source = match previous {
                Some(mut fade) => {
                    // A pause or resume since the last sync must land before the pose is read.
                    fade.set_playing(animator.is_playing(), time);
                    let weight = fade.weight_at(now);
                    let Fade { kind, source, .. } = *fade;
                    match (kind, source) {
                        // Whether the blended clip is loaded decides the pose, and only
                        // `sync_transitions` can tell. Its copy is paused with the animator, so
                        // it fades out still if the animator was paused.
                        (
                            Kind::Blend { .. },
                            Source::Playing {
                                animator: blend, ..
                            },
                        ) => Source::Blended(BlendedPose {
                            current: animator.clone(),
                            blend,
                            weight,
                            at: now,
                        }),
                        (_, source) => source.under(animator.clone(), weight, now),
                    }
                }
                None => Source::playing(animator.clone()),
            };
            // Whatever fades out of a paused animator stays still, as the animator was, also a
            // pose carried over from a fade that still showed it alone.
            if !animator.is_playing()
                && let Source::Playing { playing, .. } = &mut source
            {
                *playing = false;
            }
            self.fade = Some(Box::new(Fade {
                source,
                weight: 1.0,
                target: 0.0,
                duration: transition_duration.as_secs_f64(),
                anchor: now,
                playing: animator.is_playing(),
                loaded: true,
                source_loaded: true,
                kind: Kind::Transition { clip: clip.id() },
            }));
        }
        animator.play(clip, time);
        if let Some(fade) = &mut self.fade {
            fade.set_playing(true, time);
        }
    }

    /// Whether a fade started by [`play`](Self::play) is running, including one waiting for its
    /// clip to load. False for a blend, also while it is being stopped.
    ///
    /// Reflects the end of a fade once the plugin has seen it, in `PostUpdate`: one cut by
    /// [`VatAnimator::play`], or whose weight just reached 0, is reported until then.
    pub fn is_fading(&self) -> bool {
        self.fade.as_ref().is_some_and(|fade| !fade.is_blend())
    }

    /// The weight of the pose being faded out by [`play`](Self::play) at `time`: 1 when a fade
    /// starts, 0 without one.
    ///
    /// Reflects pausing the animator and loading its clip once the plugin has seen them, in
    /// `PostUpdate`.
    pub fn outgoing_weight(&self, time: &Time) -> f32 {
        self.fade
            .as_ref()
            .filter(|fade| !fade.is_blend())
            .map_or(0.0, |fade| fade.weight_at(time.elapsed_secs_f64()))
    }

    /// The clip being faded out by [`play`](Self::play), while that pose is a clip playing on.
    /// `None` without a fade, for a blend, and while the pose faded out is a frozen one, as after
    /// an interruption (or one `PostUpdate` has not resolved yet).
    ///
    /// Reflects the end of a fade once the plugin has seen it, in `PostUpdate`: one cut by
    /// [`VatAnimator::play`], or whose weight just reached 0, is reported until then.
    pub fn outgoing_clip(&self) -> Option<&Handle<VatAnimationClip>> {
        self.fade
            .as_ref()
            .filter(|fade| !fade.is_blend())
            .and_then(|fade| fade.outgoing_clip())
    }

    /// Mixes `clip` over the animator's clip, bringing its weight to `weight` over `duration`
    /// (`Duration::ZERO`: at once), and holds it there. Returns the blended clip's playback.
    ///
    /// The blended clip plays from its start at the animator's speed, on its own: the animator is
    /// not touched, and the blended clip never triggers [`VatClipFinished`]. If `clip` is blended
    /// already, it keeps playing where it is and only its weight moves: to a new `weight` from its
    /// value now, over `duration`. Asking again for the weight it already moves to, or rests at,
    /// changes nothing (unless with `Duration::ZERO`, which gets there at once), so this can be
    /// called every frame. A fade or a blend of another clip is cut.
    ///
    /// The weight moves linearly and stays at `weight`, at 0 too, until
    /// [`stop_blend`](Self::stop_blend), [`play`](Self::play) (which fades out of the blended
    /// pose) or the removal of this component or the animator. Switching the animator's clip with
    /// [`VatAnimator::play`] keeps the blend. `weight` is clamped to `0..=1`; a non-finite one
    /// counts as 0. A clip that is not loaded shows nothing, and the weight starts moving once
    /// both clips are loaded.
    ///
    /// Call it before [`VatSystems`] for the blend to show this frame.
    ///
    /// [`VatClipFinished`]: crate::data::VatClipFinished
    pub fn blend(
        &mut self,
        animator: &VatAnimator,
        clip: Handle<VatAnimationClip>,
        weight: f32,
        duration: Duration,
        time: &Time,
    ) -> VatBlendLayer<'_> {
        let now = time.elapsed_secs_f64();
        // No caller float reaches the GPU unchecked.
        let weight = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut fade = match self.fade.take() {
            Some(mut fade) if fade.is_blend() && fade.outgoing_clip() == Some(&clip) => {
                // A pause or resume since the last sync must land before the weight is read.
                fade.set_playing(animator.is_playing(), time);
                fade
            }
            _ => {
                let mut blended = animator.clone();
                blended.play(clip, time);
                let mut fade = Box::new(Fade {
                    source: Source::playing(blended),
                    weight: 0.0,
                    target: 0.0,
                    duration: 1.0,
                    anchor: now,
                    playing: true,
                    loaded: true,
                    source_loaded: true,
                    kind: Kind::Blend { stopping: false },
                });
                // Frozen at its first frame while the animator is paused.
                fade.set_playing(animator.is_playing(), time);
                fade
            }
        };
        fade.ramp_to(weight, duration, now);
        fade.kind = Kind::Blend { stopping: false };
        self.fade = Some(fade);
        self.blend_layer_mut().expect("a blend plays its clip")
    }

    /// The blended clip's playback, from [`blend`](Self::blend) until the blend is dropped.
    ///
    /// Taking it marks the component changed, so read the blended clip's state with
    /// [`blend_speed`](Self::blend_speed) and [`blend_elapsed`](Self::blend_elapsed) instead.
    pub fn blend_layer_mut(&mut self) -> Option<VatBlendLayer<'_>> {
        match self.fade.as_deref_mut() {
            Some(Fade {
                kind: Kind::Blend { .. },
                source: Source::Playing { animator, .. },
                ..
            }) => Some(VatBlendLayer { animator }),
            _ => None,
        }
    }

    /// Fades the blended clip out over `duration` and drops the blend. `Duration::ZERO`, or a
    /// blend that shows nothing (at weight 0, or its clip not loaded), drops it this frame.
    ///
    /// A blend already falling to 0, as after an earlier call, keeps its fall: calling it again
    /// changes nothing unless with `Duration::ZERO`, so it can be called every frame.
    /// [`blend`](Self::blend) holds a blend being stopped again. Without a blend it does nothing;
    /// a fade started by [`play`](Self::play) is not affected.
    ///
    /// Call it before [`VatSystems`] for the change to show this frame.
    pub fn stop_blend(&mut self, duration: Duration, time: &Time) {
        let Some(mut fade) = self.fade.take_if(|fade| fade.is_blend()) else {
            return;
        };
        if !duration.is_zero() {
            fade.ramp_to(0.0, duration, time.elapsed_secs_f64());
            fade.kind = Kind::Blend { stopping: true };
            self.fade = Some(fade);
        }
    }

    /// The blended clip, from [`blend`](Self::blend) until the blend is dropped.
    pub fn blend_clip(&self) -> Option<&Handle<VatAnimationClip>> {
        self.blended().map(VatAnimator::current_clip)
    }

    /// The weight of the blended clip at `time`; 0 without a blend, or while its clip is not
    /// loaded.
    ///
    /// Reflects pausing the animator and loading the clips once the plugin has seen them, in
    /// `PostUpdate`.
    pub fn blend_weight(&self, time: &Time) -> f32 {
        self.fade
            .as_ref()
            .filter(|fade| fade.is_blend())
            .map_or(0.0, |fade| fade.shown_weight(time.elapsed_secs_f64()))
    }

    /// The weight the blend moves to or rests at, as asked for (clamped to `0..=1`), whether its
    /// clip shows yet or not: 0 for a blend being stopped. `None` without a blend.
    pub fn blend_target(&self) -> Option<f32> {
        self.fade
            .as_ref()
            .filter(|fade| fade.is_blend())
            .map(|fade| fade.target)
    }

    /// The blended clip's own speed multiplier, if there is a blend.
    pub fn blend_speed(&self) -> Option<f32> {
        self.blended().map(VatAnimator::speed)
    }

    /// The blended clip's playback position in seconds, if there is a blend. Not wrapped: a
    /// looping clip keeps counting up.
    ///
    /// Reflects pausing the animator once the plugin has seen it, in `PostUpdate`.
    pub fn blend_elapsed(&self, time: &Time) -> Option<f32> {
        self.blended().map(|blended| blended.elapsed(time))
    }

    /// The copy of the animator that plays the blended clip.
    fn blended(&self) -> Option<&VatAnimator> {
        match self.fade.as_deref() {
            Some(Fade {
                kind: Kind::Blend { .. },
                source: Source::Playing { animator, .. },
                ..
            }) => Some(animator),
            _ => None,
        }
    }

    /// Whether the meshes show a second pose, of a fade or a blend.
    fn has_second_pose(&self) -> bool {
        self.fade.is_some()
    }
}

/// The playback of a blended clip, separate from the animator's. Borrowed from
/// [`VatTransitions`] by [`blend`](VatTransitions::blend) and
/// [`blend_layer_mut`](VatTransitions::blend_layer_mut).
///
/// It has no pause of its own: pausing the animator pauses it too, and a speed of 0 holds it
/// still. Changes show this frame when made before [`VatSystems`], also while the animator is
/// paused.
#[derive(Debug)]
pub struct VatBlendLayer<'a> {
    animator: &'a mut VatAnimator,
}

impl VatBlendLayer<'_> {
    /// Sets the blended clip's own speed multiplier (1.0 is normal speed, negative plays
    /// backwards) without moving it. Chainable.
    pub fn set_speed(&mut self, speed: f32, time: &Time) -> &mut Self {
        self.animator.set_speed(speed, time);
        self
    }

    /// Jumps the blended clip to `seconds` into the clip. Chainable.
    pub fn seek(&mut self, seconds: f32, time: &Time) -> &mut Self {
        self.animator.seek(seconds, time);
        self
    }
}

/// An animator and its transitions, queried together: `Query<VatPlayback>`. The methods of its
/// items fade, blend and stop a blend with the entity's own animator; read state through the two
/// fields, which marks neither component changed.
///
/// It borrows both components mutably, so a system that only reads should query
/// `(&VatAnimator, &VatTransitions)`, or the generated read-only form `VatPlaybackReadOnly`, to
/// run in parallel with other readers. The [`VatTransitions`] methods remain for code that holds
/// the two components separately.
#[derive(QueryData)]
#[query_data(mutable)]
pub struct VatPlayback {
    /// The entity's animator.
    pub animator: &'static mut VatAnimator,
    /// The entity's transitions.
    pub transitions: &'static mut VatTransitions,
}

impl VatPlaybackItem<'_, '_> {
    /// [`VatTransitions::play`] with this entity's animator: plays `clip` from its start, fading
    /// out the pose shown now over `transition_duration`.
    pub fn play(
        &mut self,
        clip: Handle<VatAnimationClip>,
        transition_duration: Duration,
        time: &Time,
    ) {
        self.transitions
            .play(&mut self.animator, clip, transition_duration, time);
    }

    /// [`VatTransitions::blend`] with this entity's animator: mixes `clip` over its clip, bringing
    /// its weight to `weight` over `duration`, and holds it there.
    pub fn blend(
        &mut self,
        clip: Handle<VatAnimationClip>,
        weight: f32,
        duration: Duration,
        time: &Time,
    ) -> VatBlendLayer<'_> {
        self.transitions
            .blend(&self.animator, clip, weight, duration, time)
    }

    /// [`VatTransitions::stop_blend`]: fades the blended clip out over `duration` and drops the
    /// blend.
    pub fn stop_blend(&mut self, duration: Duration, time: &Time) {
        self.transitions.stop_blend(duration, time);
    }
}

/// A second pose, `source`, mixed over the animator's: a fade started by `play` or a blend.
#[derive(Debug, Clone)]
struct Fade {
    source: Source,
    /// Weight of `source` at `anchor`.
    weight: f32,
    /// The weight moves linearly toward this one and stops there.
    target: f32,
    /// Seconds the weight takes to move by 1.
    duration: f64,
    /// App time in seconds that `weight`, and a playing source's anchor, refer to.
    anchor: f64,
    /// The animator's play state the fade was last brought up to date with.
    playing: bool,
    /// Whether the animator's clip was loaded when last checked.
    loaded: bool,
    /// Whether the clip a playing source plays was loaded when last checked.
    source_loaded: bool,
    kind: Kind,
}

/// What a second pose is for, which decides when it ends.
#[derive(Debug, Clone, Copy)]
enum Kind {
    /// Started by `play`, leading into `clip`: the animator switching to another one cuts it,
    /// and it ends at weight 0.
    Transition { clip: AssetId<VatAnimationClip> },
    /// Started by `blend`: kept whatever the animator plays, and held at its target until
    /// `stopping`, when it ends at weight 0.
    Blend { stopping: bool },
}

impl Fade {
    fn is_blend(&self) -> bool {
        matches!(self.kind, Kind::Blend { .. })
    }

    /// Whether the fade is still in place for `animator`: switching a fade's clip directly cuts
    /// it, while a blend belongs to the animator whatever it plays.
    fn leads_into(&self, animator: &VatAnimator) -> bool {
        match self.kind {
            Kind::Transition { clip } => animator.current_clip().id() == clip,
            Kind::Blend { .. } => true,
        }
    }

    /// The weight only moves while the animator plays and both poses' clips are loaded.
    fn running(&self) -> bool {
        self.playing && self.loaded && self.source_loaded
    }

    fn moving(&self) -> bool {
        self.running() && self.weight != self.target
    }

    fn weight_at(&self, now: f64) -> f32 {
        if !self.moving() {
            return self.weight;
        }
        // Never backwards, for a `now` from before the anchor.
        let moved = ((now - self.anchor) / self.duration).max(0.0);
        let (weight, target) = (self.weight as f64, self.target as f64);
        if target < weight {
            (weight - moved).max(target) as f32
        } else {
            (weight + moved).min(target) as f32
        }
    }

    /// The weight shown: a source whose clip is not loaded shows nothing.
    fn shown_weight(&self, now: f64) -> f32 {
        if self.source_loaded {
            self.weight_at(now)
        } else {
            0.0
        }
    }

    /// App time at which the weight reaches its target, if it is moving.
    fn end_time(&self) -> Option<f64> {
        self.moving()
            .then(|| self.anchor + (self.weight as f64 - self.target as f64).abs() * self.duration)
    }

    fn rebase(&mut self, now: f64) {
        // Exactly the target once reached, whatever the rounding.
        self.weight = if self.end_time().is_some_and(|end| end <= now) {
            self.target
        } else {
            self.weight_at(now)
        };
        self.anchor = now;
    }

    /// Moves the weight linearly from its value at `now` to `target` over `duration`. Asking again
    /// for the target it already moves to keeps the ramp, so it can be asked every frame and still
    /// arrive on time; `Duration::ZERO` always gets there at once.
    fn ramp_to(&mut self, target: f32, duration: Duration, now: f64) {
        if target == self.target && !duration.is_zero() {
            return;
        }
        self.rebase(now);
        let distance = (self.weight as f64 - target as f64).abs();
        if duration.is_zero() || distance == 0.0 {
            self.weight = target;
        } else {
            self.duration = duration.as_secs_f64() / distance;
        }
        self.target = target;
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

    fn set_loaded(&mut self, loaded: bool, source_loaded: bool, now: f64) -> bool {
        if (loaded, source_loaded) == (self.loaded, self.source_loaded) {
            return false;
        }
        self.rebase(now);
        (self.loaded, self.source_loaded) = (loaded, source_loaded);
        true
    }
}

/// The second pose: the one being faded out, or the blended clip.
#[derive(Debug, Clone)]
enum Source {
    /// A copy of the animator from just before the switch, or playing the blended clip, playing
    /// on. `playing` is its own play state, which applies while the animator plays.
    Playing {
        animator: VatAnimator,
        playing: bool,
    },
    /// Two absolute frames of the VAT texture and the weight of the second.
    Frozen { frames: [u32; 2], mix: f32 },
    /// The pose on screen when `play` interrupted a fade, frozen by `sync_transitions` once clip
    /// data is at hand: animators each sampled at an app time, frames, and blended poses, with
    /// their weights.
    Pending {
        animators: Vec<(VatAnimator, f64, f32)>,
        frames: Vec<(u32, f32)>,
        blended: Vec<(BlendedPose, f32)>,
    },
    /// The pose on screen when `play` ended a blend, resolved by `sync_transitions`.
    Blended(BlendedPose),
}

/// The pose on screen when `play` ended a blend at app time `at`: `blend` at `weight` over
/// `current`, or `current` alone if the blended clip is not loaded, which only a system can tell.
#[derive(Debug, Clone)]
struct BlendedPose {
    current: VatAnimator,
    blend: VatAnimator,
    weight: f32,
    at: f64,
}

impl BlendedPose {
    /// The weight `blend` shows: none while its clip is not loaded.
    fn shown_weight(&self, clips: &Assets<VatAnimationClip>) -> f32 {
        if clips.contains(self.blend.current_clip()) {
            self.weight
        } else {
            0.0
        }
    }
}

impl Source {
    fn playing(animator: VatAnimator) -> Self {
        Self::Playing {
            playing: animator.is_playing(),
            animator,
        }
    }

    /// The pose on screen with `self` at `weight` over `current`, as the source of a new fade.
    fn under(self, current: VatAnimator, weight: f32, now: f64) -> Self {
        match weight {
            // Only `self` shows, so it goes on as it is.
            weight if weight >= 1.0 => self,
            weight if weight > 0.0 => self.interrupted(current, weight, now),
            _ => Self::playing(current),
        }
    }

    /// The pose of a fade from `self` to `current` with `self` at `weight`, to be frozen.
    fn interrupted(self, current: VatAnimator, weight: f32, now: f64) -> Self {
        let mut animators = vec![(current, now, 1.0 - weight)];
        let mut frames = Vec::new();
        let mut blended = Vec::new();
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
                blended: inner_blended,
            } => {
                animators.extend(inner.into_iter().map(|(a, at, w)| (a, at, w * weight)));
                frames.extend(inner_frames.into_iter().map(|(f, w)| (f, w * weight)));
                blended.extend(inner_blended.into_iter().map(|(p, w)| (p, w * weight)));
            }
            // Its share depends on whether the blended clip is loaded, which `freeze` can tell.
            Self::Blended(pose) => blended.push((pose, weight)),
        }
        Self::Pending {
            animators,
            frames,
            blended,
        }
    }
}

/// Freezes a pending pose: each animator, including those of a blended pose as it showed, is
/// reduced to its nearest frame at its instant, then the two heaviest frames are kept. `None` if
/// no clip data is available.
fn freeze(
    animators: &[(VatAnimator, f64, f32)],
    frames: &[(u32, f32)],
    blended: &[(BlendedPose, f32)],
    clips: &Assets<VatAnimationClip>,
    time: &Time,
) -> Option<Source> {
    let now = time.elapsed_secs_f64();
    let wrap_base = now - time.elapsed_secs_wrapped_f64();
    let mut weighted = frames.to_vec();
    let blended = blended.iter().flat_map(|(pose, share)| {
        let weight = pose.shown_weight(clips);
        [
            (&pose.current, pose.at, share * (1.0 - weight)),
            (&pose.blend, pose.at, share * weight),
        ]
    });
    let animators = animators.iter().map(|(a, at, w)| (a, *at, *w));
    for (animator, at, weight) in animators.chain(blended) {
        let Some(clip) = clips.get(animator.current_clip()) else {
            continue;
        };
        // Exactly this frame's `globals.time` when `at` is now.
        let t = if at == now {
            time.elapsed_secs_wrapped()
        } else {
            (at - wrap_base) as f32
        };
        // The data the GPU got, so the frame kept is the one shown.
        let data = finite(animator.instance_data(clip, wrap_base));
        let (curr, next, blend) = sample_frames(&data, t);
        weighted.push((if blend < 0.5 { curr } else { next }, weight));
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
        Source::Playing { ref animator, .. } => {
            match clips
                .get(animator.current_clip())
                .filter(|_| fade.source_loaded)
            {
                Some(clip) => slot.outgoing = finite(animator.instance_data(clip, wrap_base)),
                // A clip that is not loaded shows nothing.
                None => return slot,
            }
        }
        Source::Frozen {
            frames: [a, b],
            mix,
        } => {
            (slot.frozen_frame_a, slot.frozen_frame_b) = (a, b);
            slot.frozen_mix = mix;
            slot.frozen = 1;
        }
        // Resolved before slots are written; shows the current pose until then.
        Source::Pending { .. } | Source::Blended(_) => return slot,
    }
    if fade.moving() {
        // weight = W + sign * (t + wrap_base - anchor) / duration, for shader time t. The shader
        // only stops it at 0 and 1, so `sync_transitions` pins it at its target in time.
        let sign = if fade.target > fade.weight { 1.0 } else { -1.0 };
        slot.weight_rate = (sign / fade.duration) as f32;
        slot.weight_offset =
            (fade.weight as f64 - sign * (fade.anchor - wrap_base) / fade.duration) as f32;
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

/// Every entity whose second pose's weight is moving, and the app time it reaches its target. A
/// weight at rest is left out, so a held blend costs nothing per frame.
#[derive(Resource, Default)]
struct ActiveFades(EntityHashMap<f64>);

/// The fades `sync_transitions` saw play out this frame, for `trigger_transitions_finished`.
#[derive(Resource, Default)]
struct FinishedTransitions(Vec<VatTransitionFinished>);

/// Triggered on the entity holding the animator when a fade started by [`VatTransitions::play`]
/// ends because its weight reached 0: the animator's clip shows alone from then on.
///
/// It is not triggered for a fade that something else ended first: `Duration::ZERO`, a
/// [`VatAnimator::play`] to another clip, another `play` or a `blend` in its place (also on the
/// frame it would have ended), the asset of the clip faded out going away, or the removal or
/// replacement of the animator or of its [`VatTransitions`]. Nor for a blend, also not one that
/// `stop_blend` fades out.
///
/// Like [`VatClipFinished`], it is triggered after the frame's GPU data is written, so a change of
/// playback made from its observer shows from the next frame.
///
/// [`VatClipFinished`]: crate::data::VatClipFinished
#[derive(EntityEvent, Debug, Clone)]
pub struct VatTransitionFinished {
    /// The entity holding the animator.
    pub entity: Entity,
    /// The clip the fade led into: the animator's clip.
    pub clip: Handle<VatAnimationClip>,
}

/// Triggers the [`VatTransitionFinished`] events `sync_transitions` found this frame.
fn trigger_transitions_finished(mut finished: ResMut<FinishedTransitions>, mut commands: Commands) {
    for event in finished.0.drain(..) {
        commands.trigger(event);
    }
}

/// On a mesh that is fading or blending, in place of its `MeshMaterial3d<VatStandardMaterial>`:
/// the plain material the mesh was taken off, which it returns to when the fade or blend ends.
///
/// The plugin inserts and removes it; it can only be read. To change the material of such a mesh,
/// insert a `MeshMaterial3d<VatStandardMaterial>` as on any other mesh: the fade goes on with the
/// new material, from the same frame if it is inserted before [`VatSystems`], and this component
/// then holds the new material.
// A copy of the mesh needs it too.
#[derive(Component, Debug, Clone)]
pub struct VatFadingFrom(Handle<VatStandardMaterial>);

impl VatFadingFrom {
    /// The plain material of the mesh.
    pub fn material(&self) -> &Handle<VatStandardMaterial> {
        &self.0
    }
}

/// Meshes that got a VAT material, a link or an animator since the last swap, which may have to
/// join or leave a fade.
#[derive(Resource, Default)]
struct SwapCandidates(Vec<Entity>);

fn queue_swap_candidate(
    insert: On<
        Insert<(
            MeshMaterial3d<VatStandardMaterial>,
            MeshMaterial3d<VatBlendMaterial>,
            VatAnimatorOf,
            VatAnimator,
        )>,
    >,
    animated: Query<&VatAnimatedMeshes>,
    mut candidates: ResMut<SwapCandidates>,
) {
    candidates.0.push(insert.entity);
    // An animator that comes in now drives the meshes still linked to its entity.
    let linked = animated
        .get(insert.entity)
        .into_iter()
        .flat_map(VatAnimatedMeshes::iter);
    candidates.0.extend(linked);
}

/// Ends the fade or blend of an animator as it is removed or replaced, so a new animator does not
/// inherit it, while one started on the new animator before `PostUpdate` survives.
fn end_fade_with_animator(
    discard: On<Discard<VatAnimator>>,
    mut transitions: Query<&mut VatTransitions>,
) {
    if let Ok(mut transitions) = transitions.get_mut(discard.entity)
        && transitions.fade.is_some()
    {
        transitions.fade = None;
    }
}

/// What to do while the pipelines of the blend material compile.
///
/// A mesh is drawn with a second material while it fades or blends (see [`VatTransitions`]). The
/// first time a given mesh and material combination fades or blends, the render pipelines of that
/// material have to be compiled, and Bevy does not draw a mesh whose pipeline is still compiling.
///
/// The compilation takes a frame or two once the graphics driver has cached the shaders, and
/// noticeably longer the first time an application runs.
///
/// This only concerns the blend material's pipelines: plain VAT meshes and everything else compile
/// as Bevy does by default, so an app that never fades or blends sees no difference. It has no
/// effect on macOS and the web, where Bevy always compiles pipelines synchronously.
///
/// It can be changed at any time, for example `Blocking` while loading and `Async` during
/// gameplay.
///
/// To compile them while loading instead, on any platform, blend the animator's own clip at weight
/// 0, which puts its meshes on the blend material, with
/// `transitions.blend(&animator, animator.current_clip().clone(), 0.0, Duration::ZERO, &time)`,
/// and end it once loading is done with `transitions.stop_blend(Duration::ZERO, &time)`. The
/// meshes must be in view for a frame or two for their pipelines to be requested; the compilation
/// itself then takes as long as it takes, waited for under `Blocking`, in the background under
/// `Async` (with the meshes missing until it is done).
#[derive(Resource, ExtractResource, Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Resource, Default)]
#[extract_app(RenderApp)]
pub enum VatPipelineCompilation {
    /// Wait for them, so a mesh is never missing when its first fade or blend starts. Costs one
    /// stall, as long as the compilation, the first time a mesh and material combination fades or
    /// blends. (default)
    #[default]
    Blocking,
    /// Bevy's default: never stall, but a mesh is missing until its pipelines are ready when its
    /// first fade or blend starts.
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
pub(crate) fn is_blend_pipeline(descriptor: &RenderPipelineDescriptor) -> bool {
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
        .init_resource::<FinishedTransitions>()
        .init_resource::<SwapCandidates>()
        .add_observer(queue_swap_candidate)
        .add_observer(end_fade_with_animator)
        .add_systems(
            PostUpdate,
            (
                // Bevy's automatic sync point applies the swap before the slots are written.
                (sync_transitions, swap_materials)
                    .chain()
                    .before(update_instance_data),
                update_blend_slots
                    .after(update_instance_data)
                    .before(track_clip_finish),
                // After every slot write, so a change made by an observer shows from the next frame,
                // and before the clip events, so the two kinds always come in the same order.
                trigger_transitions_finished
                    .after(update_blend_slots)
                    .before(track_clip_finish),
            )
                .in_set(VatSystems),
        );
}

/// Brings every fade and blend up to date with its animator: a clip switched with
/// [`VatAnimator::play`] cuts a fade, pausing stops either, the weight only moves once the clips
/// are loaded and stops at its target, an interrupted pose is frozen, and a fade whose weight
/// reached 0, or whose outgoing clip is gone, ends, as does a blend stopped down to 0.
///
/// Like `track_clip_finish`, it only looks at animators or transitions that changed, at every fade
/// and blend when a clip loads or is removed, and otherwise at the deadlines of moving weights.
fn sync_transitions(
    time: Res<Time>,
    clips: Res<Assets<VatAnimationClip>>,
    mut clip_events: MessageReader<AssetEvent<VatAnimationClip>>,
    mut fades: ParamSet<(
        Query<
            (Entity, &VatAnimator, &mut VatTransitions),
            Or<(Changed<VatAnimator>, Changed<VatTransitions>)>,
        >,
        Query<(Entity, &VatAnimator, &mut VatTransitions)>,
    )>,
    mut removed_animators: RemovedComponents<VatAnimator>,
    mut removed_transitions: RemovedComponents<VatTransitions>,
    mut active: ResMut<ActiveFades>,
    mut finished: ResMut<FinishedTransitions>,
) {
    let active = &mut active.0;
    let finished = &mut finished.0;
    // Their fades ended with them (see `end_fade_with_animator`); a fade started since is re-added
    // below.
    for entity in removed_animators.read().chain(removed_transitions.read()) {
        active.remove(&entity);
    }

    let mut sync = |active: &mut EntityHashMap<_>,
                    entity,
                    animator: &VatAnimator,
                    mut transitions: Mut<VatTransitions>,
                    due: bool| {
        // `tracked` belongs to the value: one put in place of a tracked one (inserted or assigned
        // anew) says false while its entity still has an entry, so it is only trusted unchanged.
        let trusted = !due && !transitions.is_changed();
        // Most animators have no second pose and nothing tracked: nothing to do, at no cost.
        if trusted && transitions.fade.is_none() && !transitions.tracked {
            return;
        }
        let (changed, ended) = sync_fade(
            &mut transitions.bypass_change_detection().fade,
            animator,
            &clips,
            &time,
        );
        if changed {
            transitions.set_changed();
        }
        if ended {
            // Sent once the slots are written, by `trigger_transitions_finished`.
            finished.push(VatTransitionFinished {
                entity,
                clip: animator.current_clip().clone(),
            });
        }
        let end = transitions.fade.as_deref().and_then(Fade::end_time);
        let tracked = &mut transitions.bypass_change_detection().tracked;
        match end {
            Some(end) => {
                active.insert(entity, end);
                *tracked = true;
            }
            None if *tracked || !trusted => {
                active.remove(&entity);
                *tracked = false;
            }
            None => {}
        }
    };
    for (entity, animator, transitions) in &mut fades.p0() {
        sync(active, entity, animator, transitions, false);
    }

    // A clip that loads can start a waiting weight; one that is removed ends a fade out of it or
    // hides a blend of it.
    let clips_changed = clip_events
        .read()
        .filter(|event| loaded_clip(event).is_some() || matches!(event, AssetEvent::Removed { .. }))
        .count()
        > 0;
    let mut all = fades.p1();
    if clips_changed {
        for (entity, animator, transitions) in &mut all {
            sync(active, entity, animator, transitions, false);
        }
    }
    let now = time.elapsed_secs_f64();
    let due: Vec<Entity> = active
        .iter()
        .filter(|(_, end)| **end <= now)
        .map(|(entity, _)| *entity)
        .collect();
    for entity in due {
        match all.get_mut(entity) {
            Ok((entity, animator, transitions)) => {
                sync(active, entity, animator, transitions, true)
            }
            Err(_) => {
                active.remove(&entity);
            }
        }
    }
}

/// Brings `fade` up to date with `animator` now. Returns whether it changed, and whether a fade
/// started by `play` ended because its weight reached 0.
fn sync_fade(
    fade: &mut Option<Box<Fade>>,
    animator: &VatAnimator,
    clips: &Assets<VatAnimationClip>,
    time: &Time,
) -> (bool, bool) {
    let Some(current) = fade else {
        return (false, false);
    };
    let now = time.elapsed_secs_f64();
    let mut changed = false;
    // First, while its animators still are as `play` left them.
    if let Source::Blended(pose) = &current.source {
        current.source = Source::playing(pose.blend.clone()).under(
            pose.current.clone(),
            pose.shown_weight(clips),
            pose.at,
        );
        changed = true;
    }
    changed |= current.set_playing(animator.is_playing(), time);
    let source_loaded = current
        .outgoing_clip()
        .is_none_or(|clip| clips.contains(clip));
    changed |= current.set_loaded(clips.contains(animator.current_clip()), source_loaded, now);
    if let Source::Pending {
        animators,
        frames,
        blended,
    } = &current.source
    {
        if let Some(frozen) = freeze(animators, frames, blended, clips, time) {
            current.source = frozen;
        }
        changed = true;
    }
    // The GPU only stops a moving weight at 0 and 1, so it is pinned on reaching its target.
    if current.end_time().is_some_and(|end| end <= now) {
        current.rebase(now);
        changed = true;
    }
    let keep = current.leads_into(animator)
        && match current.kind {
            Kind::Transition { .. } => {
                current.weight_at(now) > 0.0
                    && current.source_loaded
                    // Nothing to freeze: no clip data at all.
                    && !matches!(current.source, Source::Pending { .. })
            }
            // A blend stays while its clip is not loaded, unless it is being stopped.
            Kind::Blend { stopping } => !stopping || current.shown_weight(now) > 0.0,
        };
    if !keep {
        // Played out to its end, rather than cut by a switch or left without a pose to fade out.
        let finished = matches!(current.kind, Kind::Transition { .. })
            && current.leads_into(animator)
            && current.weight_at(now) <= 0.0
            && current.source_loaded
            && !matches!(current.source, Source::Pending { .. });
        *fade = None;
        return (true, finished);
    }
    (changed, false)
}

/// Puts each mesh on the blend material exactly while the animator driving it has a fade or a
/// blend, and back on its plain material otherwise, in the frame that changes it.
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
        Option<&VatFadingFrom>,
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
            .is_some_and(VatTransitions::has_second_pose);
        let (from, recovered) = match (from, blend) {
            (Some(from), _) => (Some(from.0.clone()), false),
            // A copy can come without `VatFadingFrom`: find the plain material of its blend material.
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
                    .insert((MeshMaterial3d(blend), VatFadingFrom(plain.0.clone())));
            }
            (true, None, Some(from)) if recovered => {
                commands.entity(mesh).insert(VatFadingFrom(from));
            }
            (false, None, Some(from)) => {
                commands
                    .entity(mesh)
                    .remove::<(MeshMaterial3d<VatBlendMaterial>, VatFadingFrom)>()
                    .insert(MeshMaterial3d(from));
            }
            // Rebuilt while leaving the fade: the new plain material stays.
            (false, Some(_), Some(_)) => {
                commands
                    .entity(mesh)
                    .remove::<(MeshMaterial3d<VatBlendMaterial>, VatFadingFrom)>();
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
        (Entity, &VatTransitions, Option<&VatAnimatedMeshes>),
        Or<(Changed<VatAnimator>, Changed<VatTransitions>)>,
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
    let fade = |source| transitions.get(source).ok().and_then(|t| t.fade.as_deref());
    // Every animator has transitions, mostly without a second pose: their meshes are on the plain
    // material, so they are passed over without a dirty entry, here and when a clip loads.
    // With no mesh on the blend material, as in a crowd that never fades, they are not even read.
    let changed_sources = (!meshes.is_empty())
        .then(|| changed_sources.iter())
        .into_iter()
        .flatten()
        .filter(|(_, transitions, _)| transitions.has_second_pose())
        .map(|(source, _, linked)| (source, linked));
    update_slots(
        &mut slots,
        &mut meshes,
        &changed_meshes,
        changed_sources,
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
            fade(source).is_some_and(|fade| {
                core::iter::once(animator.current_clip())
                    .chain(fade.outgoing_clip())
                    .any(|clip| loaded.contains(&clip.id()))
            })
        },
        |source, animator, wrap_base| blend_slot(animator, fade(source), &clips, wrap_base),
    );
}

#[cfg(test)]
pub(crate) mod tests {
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

    /// What an app does to give one fading mesh a variant of its material, such as a translucent
    /// copy: read `VatFadingFrom`, insert the copy as the plain material.
    #[test]
    fn a_plain_material_inserted_on_a_fading_mesh_replaces_the_one_it_fades_from() {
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
        let from = app.world().get::<VatFadingFrom>(entity).unwrap();
        assert_eq!(*from.material(), first);

        let mut copy = app
            .world()
            .resource::<Assets<VatStandardMaterial>>()
            .get(&first)
            .unwrap()
            .clone();
        copy.base.base_color.set_alpha(0.5);
        // Slots are handed out per material, so a copy needs a buffer of its own.
        copy.extension.instance = app
            .world_mut()
            .resource_mut::<Assets<ShaderBuffer>>()
            .add(ShaderBuffer::from(vec![VatInstanceData::default()]));
        let copy = app
            .world_mut()
            .resource_mut::<Assets<VatStandardMaterial>>()
            .add(copy);
        app.world_mut()
            .entity_mut(entity)
            .insert(MeshMaterial3d(copy.clone()));
        app.update();

        let from = app.world().get::<VatFadingFrom>(entity).unwrap();
        assert_eq!(*from.material(), copy);
        let blend = &app
            .world()
            .get::<MeshMaterial3d<VatBlendMaterial>>(entity)
            .unwrap()
            .0;
        let blend = app
            .world()
            .resource::<Assets<VatBlendMaterial>>()
            .get(blend)
            .unwrap();
        assert_eq!(blend.base.base_color.alpha(), 0.5, "drawn with the copy");
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.current, fading.current);
        assert_eq!(slot.outgoing, fading.outgoing);
        assert_eq!(
            (slot.weight_rate, slot.weight_offset),
            (fading.weight_rate, fading.weight_offset)
        );

        run(&mut app, 8);
        assert!(!has::<VatFadingFrom>(&app, entity));
        let after = &app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(entity)
            .unwrap()
            .0;
        assert_eq!(*after, copy, "back on the copy");
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    /// The systems of `PostUpdate` that conflict with one of the plugin's and are not ordered
    /// against it, once the schedule has run.
    pub(crate) fn unordered_conflicts(app: &App) -> Vec<String> {
        let schedule = app.world().resource::<Schedules>().get(PostUpdate).unwrap();
        // System names need Bevy's `debug` feature, so the plugin's systems are known by type.
        let ours = vat_system_types(app);
        let systems: HashMap<_, _> = schedule.systems().unwrap().collect();
        schedule
            .graph()
            .conflicting_systems()
            .0
            .iter()
            .filter(|(a, b, _)| {
                [a, b]
                    .iter()
                    .any(|key| ours.contains(&systems[*key].system_type()))
            })
            .map(|(a, b, _)| format!("{} / {}", systems[a].name(), systems[b].name()))
            .collect()
    }

    #[test]
    fn fade_systems_are_ordered_against_every_system_sharing_their_data() {
        let unordered = unordered_conflicts(&app());
        assert!(
            unordered.is_empty(),
            "systems conflicting with the plugin's are unordered: {unordered:#?}"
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
            update_blend_slots.system_type_id(),
            trigger_transitions_finished.system_type_id(),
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
        // Inspectors, scenes and remote tools find them as a component and a resource.
        let transitions = TypeId::of::<VatTransitions>();
        let compilation = TypeId::of::<VatPipelineCompilation>();
        assert!(
            registry
                .get_type_data::<ReflectComponent>(transitions)
                .is_some()
        );
        assert!(
            registry
                .get_type_data::<ReflectDefault>(transitions)
                .is_some()
        );
        assert!(
            registry
                .get_type_data::<ReflectResource>(compilation)
                .is_some()
        );
        assert!(
            registry
                .get_type_data::<ReflectDefault>(compilation)
                .is_some()
        );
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
                    builder.deny::<VatFadingFrom>();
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
                        builder.deny::<VatFadingFrom>();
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
                .and_then(|transitions| transitions.fade.as_deref())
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
        // Exactly the moving weights are tracked, each with its deadline.
        let active = &world.resource::<ActiveFades>().0;
        let deadline = |entity| {
            world.get::<VatAnimator>(entity)?;
            world
                .get::<VatTransitions>(entity)?
                .fade
                .as_ref()?
                .end_time()
        };
        if let Some((entity, end)) = active.iter().find(|(e, end)| deadline(**e) != Some(**end)) {
            return Err(format!(
                "{entity} is tracked until {end} without that deadline"
            ));
        }
        if let Some(entity) = animators
            .into_iter()
            .find(|entity| deadline(*entity).is_some() && !active.contains_key(entity))
        {
            return Err(format!("{entity} moves untracked"));
        }
        Ok(())
    }

    /// Runs `steps` steps of random edits, each followed by one to three checked frames. With
    /// `blends`, the edits include blends, stops and changes to the blended clip.
    fn random_scenario(seed: u64, steps: usize, blends: bool) -> Result<(), String> {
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
                let edit: Option<Edit> = match rng.below(if blends { 19 } else { 16 }) {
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
                    16 => {
                        let weight = [0.0, 0.3, 0.7, 1.0][rng.below(4)];
                        Some(Box::new(move |animator, mut transitions, time| {
                            transitions.blend(&animator, clip, weight, duration, time);
                        }))
                    }
                    17 => Some(Box::new(move |_, mut transitions, time| {
                        transitions.stop_blend(duration, time)
                    })),
                    18 => Some(Box::new(|_, mut transitions, time| {
                        if let Some(mut layer) = transitions.blend_layer_mut() {
                            layer.set_speed(-0.5, time).seek(0.2, time);
                        }
                    })),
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
            if let Err(error) = random_scenario(seed * 7919 + 13, 50, false) {
                panic!("{error}");
            }
        }
    }

    #[test]
    fn random_scenarios_with_blends_keep_materials_slots_and_tracking_consistent() {
        for seed in 1..=24 {
            if let Err(error) = random_scenario(seed * 6007 + 29, 50, true) {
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

    // ---------- blends ----------

    /// Runs a frame that blends `clip` over `entity`'s clip.
    fn blend_to(
        app: &mut App,
        entity: Entity,
        clip: &Handle<VatAnimationClip>,
        weight: f32,
        duration: Duration,
    ) {
        let clip = clip.clone();
        frame_with(app, entity, move |animator, mut transitions, time| {
            transitions.blend(&animator, clip, weight, duration, time);
        });
    }

    /// Runs a frame that stops `entity`'s blend.
    fn stop_blend_of(app: &mut App, entity: Entity, duration: Duration) {
        frame_with(app, entity, move |_, mut transitions, time| {
            transitions.stop_blend(duration, time)
        });
    }

    fn blend_weight_of(app: &App, entity: Entity) -> f32 {
        transitions_of(app, entity).blend_weight(&now(app))
    }

    fn missing_clip(app: &App) -> Handle<VatAnimationClip> {
        app.world()
            .resource::<Assets<VatAnimationClip>>()
            .reserve_handle()
    }

    /// Loads `handle` as a looping clip of 8 frames after `start`, at 8 fps.
    fn load(app: &mut App, handle: &Handle<VatAnimationClip>, start: u32) {
        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .insert(
                handle,
                VatAnimationClip {
                    start_frame: start,
                    end_frame: start + 8,
                    frame_rate: 8.0,
                    looping: true,
                },
            )
            .unwrap();
    }

    /// The frame `freeze` keeps for `data` at shader time `t`.
    fn nearest_frame(data: &VatInstanceData, t: f32) -> u32 {
        let (curr, next, mix) = sample_frames(data, t);
        if mix < 0.5 { curr } else { next }
    }

    #[test]
    fn a_blend_plays_its_clip_from_the_start_over_the_untouched_animator() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let once = clip(&mut app, 8, 4, false); // 0.5 s, 1 s at the animator's speed
        let animator = animator(&mut app, &walk).with_speed(0.5);
        let entity = spawn(&mut app, animator);
        let before = animator_of(&app, entity).clone();

        blend_to(&mut app, entity, &once, 0.5, ms(500));
        let time = now(&app);
        let transitions = transitions_of(&app, entity);
        assert_eq!(transitions.blend_clip(), Some(&once));
        assert_eq!(transitions.blend_speed(), Some(0.5), "the animator's speed");
        assert_eq!(transitions.blend_elapsed(&time), Some(0.0));
        assert!(!transitions.is_fading());
        assert_eq!(transitions.outgoing_weight(&time), 0.0);
        let animator = animator_of(&app, entity);
        assert_eq!(animator.current_clip(), &walk);
        assert_eq!(animator.elapsed(&time), before.elapsed(&time));
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.current, expected_instance(&app, animator));
        assert_eq!(slot.outgoing.start_frame, 8);
        assert!(
            progress(&app, &slot.outgoing).abs() < 1e-6,
            "from its start"
        );
        assert_eq!(weight_now(&app, entity), 0.0);

        // Up by 0.125 a frame, then held.
        for expected in [0.125, 0.25, 0.375, 0.5, 0.5, 0.5] {
            app.update();
            assert_eq!(blend_weight_of(&app, entity), expected);
            assert!((weight_now(&app, entity) - expected).abs() < 1e-6);
        }
        run(&mut app, 4);
        assert!(transitions_of(&app, entity).blend_elapsed(&now(&app)) > Some(0.5));
        assert!(
            app.world().resource::<Finished>().0.is_empty(),
            "the blended one-shot ended without an event"
        );
    }

    #[test]
    fn a_blend_cuts_a_fade_or_a_blend_of_another_clip() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(1000));
        app.update();

        for (clip, weight, start) in [(&jump, 0.5, 16), (&walk, 0.25, 0)] {
            blend_to(&mut app, entity, clip, weight, Duration::ZERO);
            let transitions = transitions_of(&app, entity);
            assert!(!transitions.is_fading());
            assert_eq!(transitions.blend_clip(), Some(clip));
            assert_eq!(animator_of(&app, entity).current_clip(), &run_clip);
            let slot = blend_slot_of(&app, entity);
            assert_eq!((slot.frozen, slot.outgoing.start_frame), (0, start));
            assert!(
                same_cycle(progress(&app, &slot.outgoing), 0.0),
                "from its start"
            );
            assert_eq!(weight_now(&app, entity), weight);
            run(&mut app, 2);
        }
    }

    #[test]
    fn blending_the_same_clip_again_moves_only_its_weight() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, ms(500));
        let start = now(&app).elapsed_secs();
        // Where the blended clip is: it plays on from `start`, at speed 1 over 1 s.
        let plays_on = |app: &App| {
            let slot = blend_slot_of(app, entity);
            same_cycle(
                progress(app, &slot.outgoing),
                now(app).elapsed_secs() - start,
            )
        };
        run(&mut app, 2);
        assert_eq!(blend_weight_of(&app, entity), 0.25);

        // Rising: from 0.375 to 1 over 0.625 s.
        blend_to(&mut app, entity, &run_clip, 1.0, ms(625));
        assert_eq!(blend_weight_of(&app, entity), 0.375);
        assert!(plays_on(&app));
        run(&mut app, 2);
        assert_eq!(blend_weight_of(&app, entity), 0.625);

        // Being stopped: from 0.75 to 0 over 1 s, then held again.
        stop_blend_of(&mut app, entity, ms(1000));
        assert_eq!(blend_weight_of(&app, entity), 0.75);
        app.update();
        assert!((blend_weight_of(&app, entity) - 0.65625).abs() < 1e-6);
        blend_to(&mut app, entity, &run_clip, 0.75, Duration::ZERO);
        assert!(plays_on(&app));
        run(&mut app, 10);
        assert_eq!(blend_weight_of(&app, entity), 0.75);
        assert_eq!(transitions_of(&app, entity).blend_clip(), Some(&run_clip));
        assert!(plays_on(&app));
    }

    #[test]
    fn a_held_blend_stays_at_weight_zero_and_its_clip_plays_on() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        let start = now(&app).elapsed_secs();

        blend_to(&mut app, entity, &run_clip, 0.0, ms(250));
        run(&mut app, 8);
        assert_eq!(transitions_of(&app, entity).blend_clip(), Some(&run_clip));
        assert_eq!(blend_weight_of(&app, entity), 0.0);
        assert_eq!(weight_now(&app, entity), 0.0, "still on the blend material");
        assert_eq!(active_fades(&app), 0);

        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        let slot = blend_slot_of(&app, entity);
        assert!(
            same_cycle(
                progress(&app, &slot.outgoing),
                now(&app).elapsed_secs() - start
            ),
            "continued, not restarted"
        );
        assert_eq!(weight_now(&app, entity), 0.5);
    }

    #[test]
    fn blend_weights_are_clamped_and_never_pass_their_target() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        let cases = [
            (f32::NAN, 0.0),
            (f32::INFINITY, 0.0),
            (f32::NEG_INFINITY, 0.0),
            (2.0, 1.0),
            (-0.5, 0.0),
            (0.25, 0.25),
        ];
        for (weight, expected) in cases {
            blend_to(&mut app, entity, &run_clip, weight, Duration::ZERO);
            assert_eq!(blend_weight_of(&app, entity), expected, "{weight}");
            let slot = blend_slot_of(&app, entity);
            assert_eq!((slot.weight_rate, slot.weight_offset), (0.0, expected));
        }

        // The slot's weight at the shader time of every frame across the end of the ramp.
        for (from, to) in [(0.0, 0.7), (0.7, 0.2)] {
            blend_to(&mut app, entity, &run_clip, from, Duration::ZERO);
            blend_to(&mut app, entity, &run_clip, to, ms(300));
            assert_eq!(active_fades(&app), 1);
            let mut reached = false;
            for frame in 0..5 {
                let shown = weight_now(&app, entity);
                let beyond = if to > from { shown - to } else { to - shown };
                assert!(beyond <= 1e-6, "{from} -> {to}, frame {frame}: {shown}");
                assert!((shown - blend_weight_of(&app, entity)).abs() <= 1e-6);
                reached |= shown == to;
                app.update();
            }
            assert!(reached, "{from} -> {to}");
            assert_eq!(active_fades(&app), 0);
        }

        // A ramp to the weight it is at has nothing to wait for.
        blend_to(&mut app, entity, &run_clip, 0.2, ms(500));
        assert_eq!(active_fades(&app), 0);
        assert_eq!(blend_weight_of(&app, entity), 0.2);
    }

    #[test]
    fn stopping_a_blend_fades_it_out_then_drops_it() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        app.update();

        stop_blend_of(&mut app, entity, ms(250));
        let transitions = transitions_of(&app, entity);
        assert_eq!(transitions.blend_clip(), Some(&run_clip));
        assert!(!transitions.is_fading());
        assert_eq!(blend_weight_of(&app, entity), 0.5);
        app.update();
        assert_eq!(weight_now(&app, entity), 0.25);
        app.update();
        assert_eq!(transitions_of(&app, entity).blend_clip(), None);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
        assert_eq!(active_fades(&app), 0);

        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        stop_blend_of(&mut app, entity, Duration::ZERO);
        assert_eq!(transitions_of(&app, entity).blend_clip(), None);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );

        // A fade is not a blend.
        fade_to(&mut app, entity, &walk, ms(1000));
        stop_blend_of(&mut app, entity, Duration::ZERO);
        assert!(transitions_of(&app, entity).is_fading());
        assert_eq!(weight_now(&app, entity), 0.875);
    }

    #[test]
    fn a_blended_clip_that_is_not_loaded_shows_nothing_until_it_loads() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let late = missing_clip(&app);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &late, 0.5, ms(250));
        for _ in 0..3 {
            assert_eq!(transitions_of(&app, entity).blend_clip(), Some(&late));
            assert_eq!(blend_weight_of(&app, entity), 0.0);
            let slot = blend_slot_of(&app, entity);
            assert_eq!((slot.weight_rate, slot.weight_offset), (0.0, 0.0));
            assert_eq!(slot.outgoing, VatInstanceData::default());
            app.update();
        }

        load(&mut app, &late, 8);
        let mut frames = 0;
        while blend_weight_of(&app, entity) == 0.0 {
            assert!(frames < 3, "the weight never started to rise");
            frames += 1;
            app.update();
        }
        // Started rising one frame ago, by 0.25 a frame.
        assert_eq!(blend_weight_of(&app, entity), 0.25);
        assert!((weight_now(&app, entity) - 0.25).abs() < 1e-6);
        assert_eq!(blend_slot_of(&app, entity).outgoing.start_frame, 8);
        app.update();
        assert_eq!(weight_now(&app, entity), 0.5);
    }

    #[test]
    fn play_during_a_blend_fades_out_the_pose_on_screen_and_ends_the_blend() {
        for weight in [0.5, 1.0, 0.0] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let jump = clip(&mut app, 16, 8, true);
            let animator = animator(&mut app, &walk).with_speed(0.85);
            let entity = spawn(&mut app, animator);
            blend_to(&mut app, entity, &run_clip, weight, Duration::ZERO);
            app.update();
            let live = blend_slot_of(&app, entity);
            let before = animator_of(&app, entity).clone();

            fade_to(&mut app, entity, &jump, ms(1000));
            let (time, slot) = (now(&app), blend_slot_of(&app, entity));
            let t = time.elapsed_secs_wrapped();
            let transitions = transitions_of(&app, entity);
            assert!(transitions.is_fading(), "{weight}");
            assert_eq!(transitions.blend_clip(), None);
            assert_eq!(weight_now(&app, entity), 1.0);
            assert_eq!(slot.current.start_frame, 16);
            if weight == 0.5 {
                assert_eq!(slot.frozen, 1);
                // Exact up to half a frame per clip.
                assert!((pose(&slot, t) - pose(&live, t)).abs() <= 0.5 + 1e-3);
            } else if weight == 1.0 {
                assert_eq!(slot.frozen, 0);
                assert_eq!(slot.outgoing.start_frame, 8, "the blended clip goes on");
                assert_eq!(slot.outgoing.rate, live.outgoing.rate);
                assert!(same_cycle(
                    progress(&app, &slot.outgoing),
                    progress(&app, &live.outgoing)
                ));
            } else {
                assert_eq!(slot.frozen, 0);
                assert_eq!(slot.outgoing.start_frame, 0, "the animator's clip goes on");
                assert!(same_cycle(
                    progress(&app, &slot.outgoing),
                    before.elapsed(&time)
                ));
            }
        }

        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        fade_to(&mut app, entity, &run_clip, Duration::ZERO);
        let transitions = transitions_of(&app, entity);
        assert!(!transitions.is_fading() && transitions.blend_clip().is_none());
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    #[test]
    fn play_right_after_blending_a_clip_that_is_not_loaded_fades_from_the_animator_pose() {
        for (weight, later) in [(0.5, false), (1.0, false), (0.5, true), (1.0, true)] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let missing = missing_clip(&app);
            let animator = animator(&mut app, &walk);
            let entity = spawn(&mut app, animator);
            if later {
                blend_to(&mut app, entity, &missing, weight, Duration::ZERO);
            }
            let before = animator_of(&app, entity).clone();

            frame_with(
                &mut app,
                entity,
                move |mut animator, mut transitions, time| {
                    if !later {
                        transitions.blend(&animator, missing, weight, Duration::ZERO, time);
                    }
                    transitions.play(&mut animator, run_clip, ms(1000), time);
                },
            );
            let case = format!("weight {weight}, later {later}");
            let slot = blend_slot_of(&app, entity);
            assert_eq!(slot.frozen, 0, "{case}: not a still pose");
            assert_eq!(slot.outgoing.start_frame, 0, "{case}: walk fades out");
            assert!(slot.outgoing.rate > 0.0, "{case}: walk plays on");
            assert!(same_cycle(
                progress(&app, &slot.outgoing),
                before.elapsed(&now(&app))
            ));
            assert_eq!(slot.current.start_frame, 8);
            assert_eq!(weight_now(&app, entity), 1.0, "{case}");
            app.update();
            assert_eq!(weight_now(&app, entity), 0.875, "{case}");
        }
    }

    #[test]
    fn play_after_a_direct_switch_in_the_same_frame_starts_from_the_new_clip_and_the_blend() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let idle = clip(&mut app, 24, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        app.update();
        let live = blend_slot_of(&app, entity);

        frame_with(
            &mut app,
            entity,
            move |mut animator, mut transitions, time| {
                animator.play(jump, time);
                transitions.play(&mut animator, idle, ms(1000), time);
            },
        );
        let t = now(&app).elapsed_secs_wrapped();
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.current.start_frame, 24);
        assert_eq!(weight_now(&app, entity), 1.0);
        assert_eq!(slot.frozen, 1);
        // Jump at its start, whose first pose is stored at its end, and run where it is.
        let frames = [slot.frozen_frame_a, slot.frozen_frame_b];
        assert!(frames.contains(&24), "{frames:?}");
        assert!(
            frames.contains(&nearest_frame(&live.outgoing, t)),
            "{frames:?}"
        );
        assert_eq!(slot.frozen_mix, 0.5);
    }

    #[test]
    fn switching_the_animator_clip_directly_keeps_the_blend() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        let start = now(&app).elapsed_secs();
        app.update();

        type Change = fn(Mut<VatAnimator>, &Time);
        let next = jump.clone();
        frame_with(&mut app, entity, move |mut animator, _, time| {
            animator.play(next, time)
        });
        let changes: [Change; 4] = [
            |mut animator, time| animator.seek(0.5, time),
            |mut animator, time| animator.set_speed(2.0, time),
            |mut animator, time| animator.pause(time),
            |mut animator, time| animator.resume(time),
        ];
        for (i, change) in core::iter::once(None).chain(changes.map(Some)).enumerate() {
            if let Some(change) = change {
                frame_with(&mut app, entity, move |animator, _, time| {
                    change(animator, time)
                });
            }
            let transitions = transitions_of(&app, entity);
            assert_eq!(transitions.blend_clip(), Some(&run_clip), "change {i}");
            assert!(!transitions.is_fading());
            let slot = blend_slot_of(&app, entity);
            assert_eq!(
                slot.current,
                expected_instance(&app, animator_of(&app, entity))
            );
            assert_eq!(slot.current.start_frame, 16);
            assert_eq!(weight_now(&app, entity), 0.5);
            if i < 3 {
                // Neither the switch, `seek` nor `set_speed` moves the blended clip.
                assert_eq!(slot.outgoing.rate, 1.0);
                assert!(same_cycle(
                    progress(&app, &slot.outgoing),
                    now(&app).elapsed_secs() - start
                ));
            }
        }
    }

    #[test]
    fn pausing_the_animator_freezes_the_blend_and_its_ramp() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 1.0, ms(1000));
        run(&mut app, 2);

        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.pause(time)
        });
        let paused = blend_slot_of(&app, entity);
        let weight = weight_now(&app, entity);
        assert_eq!(weight, 0.375);
        assert_eq!(
            (
                paused.weight_rate,
                paused.outgoing.rate,
                paused.current.rate
            ),
            (0.0, 0.0, 0.0)
        );
        let elapsed = transitions_of(&app, entity).blend_elapsed(&now(&app));
        assert_eq!(active_fades(&app), 0);
        run(&mut app, 3);
        assert_eq!(blend_slot_of(&app, entity), paused);
        assert_eq!(blend_weight_of(&app, entity), weight);
        assert_eq!(
            transitions_of(&app, entity).blend_elapsed(&now(&app)),
            elapsed
        );

        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.resume(time)
        });
        let outgoing = progress(&app, &paused.outgoing);
        assert_eq!(weight_now(&app, entity), weight);
        app.update();
        assert!((weight_now(&app, entity) - (weight + 0.125)).abs() < 1e-6);
        let slot = blend_slot_of(&app, entity);
        assert!(same_cycle(progress(&app, &slot.outgoing), outgoing + 0.125));
    }

    #[test]
    fn a_blend_on_a_paused_animator_holds_its_first_frame_until_resumed() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk).paused();
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, ms(250));
        let slot = blend_slot_of(&app, entity);
        assert_eq!((slot.outgoing.rate, slot.weight_rate), (0.0, 0.0));
        assert!(same_cycle(progress(&app, &slot.outgoing), 0.0));
        assert_eq!(weight_now(&app, entity), 0.0);

        frame_with(&mut app, entity, |_, mut transitions, time| {
            let mut layer = transitions.blend_layer_mut().unwrap();
            layer.seek(0.25, time).set_speed(2.0, time);
        });
        let held = blend_slot_of(&app, entity);
        assert_eq!(held.outgoing.rate, 0.0);
        assert!(same_cycle(progress(&app, &held.outgoing), 0.25));
        run(&mut app, 3);
        assert_eq!(blend_slot_of(&app, entity), held);
        let transitions = transitions_of(&app, entity);
        assert_eq!(transitions.blend_elapsed(&now(&app)), Some(0.25));
        assert_eq!(transitions.blend_speed(), Some(2.0));
        assert_eq!(blend_weight_of(&app, entity), 0.0);

        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.resume(time)
        });
        assert_eq!(weight_now(&app, entity), 0.0);
        assert!(same_cycle(
            progress(&app, &blend_slot_of(&app, entity).outgoing),
            0.25
        ));
        app.update();
        let slot = blend_slot_of(&app, entity);
        assert!(
            same_cycle(progress(&app, &slot.outgoing), 0.5),
            "at speed 2"
        );
        assert_eq!(weight_now(&app, entity), 0.25);
        app.update();
        assert_eq!(weight_now(&app, entity), 0.5);
    }

    #[test]
    fn the_blend_layer_controls_only_the_blended_clip_from_the_frame_of_the_call() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);

        frame_with(&mut app, entity, |_, mut transitions, time| {
            transitions
                .blend_layer_mut()
                .unwrap()
                .set_speed(2.0, time)
                .seek(0.5, time);
        });
        let start = now(&app).elapsed_secs();
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.outgoing.rate, 2.0);
        assert!(same_cycle(progress(&app, &slot.outgoing), 0.5));
        assert_eq!(
            slot.current,
            expected_instance(&app, animator_of(&app, entity))
        );
        let at_speed_2 = |app: &App| {
            let slot = blend_slot_of(app, entity);
            slot.outgoing.rate == 2.0
                && same_cycle(
                    progress(app, &slot.outgoing),
                    0.5 + 2.0 * (now(app).elapsed_secs() - start),
                )
        };

        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.set_speed(3.0, time);
            animator.seek(0.1, time);
        });
        assert_eq!(blend_slot_of(&app, entity).current.rate, 3.0);
        assert!(
            at_speed_2(&app),
            "the animator does not move the blended clip"
        );

        blend_to(&mut app, entity, &run_clip, 0.25, Duration::ZERO);
        assert!(
            at_speed_2(&app),
            "a later blend keeps its speed and position"
        );
        assert_eq!(transitions_of(&app, entity).blend_speed(), Some(2.0));

        // Frozen for `play` where the layer is, at its own speed.
        let live = blend_slot_of(&app, entity);
        fade_to(&mut app, entity, &jump, ms(1000));
        let frozen = blend_slot_of(&app, entity);
        let shown = nearest_frame(&live.outgoing, now(&app).elapsed_secs_wrapped());
        assert_eq!(frozen.frozen, 1);
        assert!([frozen.frozen_frame_a, frozen.frozen_frame_b].contains(&shown));

        // Odd values behave as on the animator, and stay off the GPU.
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        for speed in [f32::NAN, f32::INFINITY] {
            frame_with(&mut app, entity, move |_, mut transitions, time| {
                transitions
                    .blend_layer_mut()
                    .unwrap()
                    .seek(-3.0, time)
                    .set_speed(speed, time);
            });
            let slot = blend_slot_of(&app, entity);
            assert!(slot.outgoing.rate.is_finite() && slot.outgoing.offset.is_finite());
        }
    }

    #[test]
    fn blends_reach_the_gpu_finite_and_continuous_across_the_clock_wrap() {
        let mut app = app();
        app.world_mut()
            .resource_mut::<Time<Virtual>>()
            .set_wrap_period(Duration::from_secs(1));
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk).with_speed(0.5);
        let entity = spawn(&mut app, animator);
        run(&mut app, 3);
        blend_to(&mut app, entity, &run_clip, 0.75, ms(750)); // at 0.75 s

        // Rising across the first wrap, held across the second.
        let mut last: Option<f32> = None;
        for frame in 0..14 {
            let slot = blend_slot_of(&app, entity);
            assert_eq!(weight_now(&app, entity), (0.125 * frame as f32).min(0.75));
            let outgoing = progress(&app, &slot.outgoing);
            if let Some(last) = last {
                assert!(same_cycle(outgoing, last + 0.0625), "frame {frame}");
            }
            last = Some(outgoing);
            app.update();
        }
        assert!(now(&app).elapsed_secs() > 2.0, "the clock wrapped twice");

        for speed in [f32::NAN, f32::INFINITY] {
            let animator = animator_of(&app, entity).clone().with_speed(speed);
            let other = spawn(&mut app, animator);
            blend_to(&mut app, other, &run_clip, 0.5, ms(250));
            let slot = blend_slot_of(&app, other);
            let floats = [
                slot.current.rate,
                slot.current.offset,
                slot.outgoing.rate,
                slot.outgoing.offset,
                slot.weight_rate,
                slot.weight_offset,
            ];
            assert!(floats.iter().all(|f| f.is_finite()), "{speed}: {slot:?}");
        }
    }

    #[test]
    fn repeated_blends_and_every_way_out_of_one_leave_nothing_behind() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator.clone());
        blend_to(&mut app, entity, &run_clip, 0.5, ms(250));
        let blend_buffer = blend_buffer_of(&app, entity);
        stop_blend_of(&mut app, entity, Duration::ZERO);
        let count = |app: &App| {
            (
                app.world().resource::<Assets<VatBlendMaterial>>().len(),
                app.world().resource::<Assets<VatStandardMaterial>>().len(),
                app.world().resource::<Assets<ShaderBuffer>>().len(),
                buffer::<VatBlendInstance>(app, &blend_buffer).len(),
            )
        };
        let before = count(&app);

        for i in 0..60 {
            let clip = if i % 3 == 0 { &walk } else { &run_clip };
            match i % 4 {
                0 | 1 => blend_to(&mut app, entity, clip, 0.25 * (i % 5) as f32, ms(250)),
                2 => stop_blend_of(&mut app, entity, ms(125 * (i % 3) as u64)),
                _ => fade_to(&mut app, entity, clip, ms(250)),
            }
            run(&mut app, i % 3);
        }
        stop_blend_of(&mut app, entity, Duration::ZERO);
        run(&mut app, 3);
        assert_eq!(count(&app), before);
        assert_eq!(active_fades(&app), 0);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );

        for exit in ["remove transitions", "remove animator", "despawn"] {
            let material = std_material(&mut app);
            let entity = spawn_on(&mut app, animator.clone(), &material);
            blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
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
                    assert_eq!(transitions_of(&app, entity).blend_clip(), None);
                }
                _ => {}
            }
            assert_eq!(
                buffer::<VatBlendInstance>(&app, &blend_buffer)[tag],
                VatBlendInstance::default(),
                "{exit}"
            );
            assert_eq!(active_fades(&app), 0, "{exit}");
        }
    }

    #[test]
    fn a_blend_reaches_exactly_the_linked_meshes_and_survives_a_material_rebuild() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let (root, first) = root_with_mesh(&mut app, &walk);
        let material = app
            .world()
            .get::<MeshMaterial3d<VatStandardMaterial>>(first)
            .unwrap()
            .0
            .clone();
        let source = app
            .world()
            .resource::<Assets<VatStandardMaterial>>()
            .get(&material)
            .unwrap()
            .base
            .clone();
        let shared = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(source);
        let second = app
            .world_mut()
            .spawn((MeshMaterial3d(shared.clone()), ChildOf(root)))
            .id();
        let other_animator = animator(&mut app, &walk).with_speed(0.25);
        let other = spawn_on(&mut app, other_animator, &shared);
        let other_slot = plain_slot_of(&app, other);

        blend_to(&mut app, root, &run_clip, 0.5, Duration::ZERO);
        for mesh in [first, second] {
            let slot = blend_slot_of(&app, mesh);
            assert_eq!(
                slot.current,
                expected_instance(&app, animator_of(&app, root))
            );
            assert_eq!(slot.outgoing.start_frame, 8);
            assert_eq!(weight_now(&app, mesh), 0.5);
        }
        assert_eq!(plain_slot_of(&app, other), other_slot);

        let blending = blend_slot_of(&app, second);
        let replacement = std_material(&mut app);
        app.world_mut()
            .entity_mut(second)
            .insert(MeshMaterial3d(replacement));
        app.update();
        assert!(!has::<MeshMaterial3d<StandardMaterial>>(&app, second));
        let slot = blend_slot_of(&app, second);
        assert_eq!(
            (slot.current, slot.outgoing, slot.weight_offset),
            (blending.current, blending.outgoing, blending.weight_offset)
        );

        stop_blend_of(&mut app, root, Duration::ZERO);
        for mesh in [first, second] {
            assert_eq!(
                plain_slot_of(&app, mesh),
                expected_instance(&app, animator_of(&app, root))
            );
        }
        assert_eq!(plain_slot_of(&app, other), other_slot);
    }

    #[test]
    fn a_held_blend_at_rest_does_no_per_frame_work() {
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
        blend_to(&mut app, entity, &run_clip, 0.5, ms(250));
        app.update();
        assert_eq!(active_fades(&app), 1, "rising");
        app.update();
        assert_eq!(app.world().resource::<Touched>().transitions, 1, "pinned");

        for _ in 0..3 {
            app.update();
            let touched = app.world().resource::<Touched>();
            assert_eq!((touched.buffers, touched.transitions), (false, 0));
            assert_eq!(active_fades(&app), 0);
            assert_eq!(weight_now(&app, entity), 0.5);
        }
    }

    #[test]
    fn a_blend_waits_while_the_animator_clip_is_not_loaded() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let late = missing_clip(&app);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 1.0, ms(1000));
        app.update();

        let next = late.clone();
        frame_with(&mut app, entity, move |mut animator, _, time| {
            animator.play(next, time)
        });
        for _ in 0..3 {
            assert_eq!(transitions_of(&app, entity).blend_clip(), Some(&run_clip));
            assert_eq!(blend_weight_of(&app, entity), 0.25);
            let slot = blend_slot_of(&app, entity);
            assert_eq!((slot.weight_rate, slot.weight_offset), (0.0, 0.25));
            assert_eq!(slot.outgoing.start_frame, 8);
            app.update();
        }

        load(&mut app, &late, 16);
        let mut frames = 0;
        while blend_weight_of(&app, entity) == 0.25 {
            assert!(frames < 3, "the weight never started to rise again");
            frames += 1;
            app.update();
        }
        assert_eq!(blend_weight_of(&app, entity), 0.375);
        assert_eq!(blend_slot_of(&app, entity).current.start_frame, 16);
    }

    #[test]
    fn stopping_a_blend_that_shows_nothing_drops_it_and_a_second_stop_changes_nothing() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let missing = missing_clip(&app);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);

        // Held at 0, and of a clip that is not loaded.
        for (clip, weight) in [(&run_clip, 0.0), (&missing, 0.5)] {
            blend_to(&mut app, entity, clip, weight, Duration::ZERO);
            app.update();
            stop_blend_of(&mut app, entity, ms(1000));
            assert_eq!(transitions_of(&app, entity).blend_clip(), None);
            assert_eq!(
                plain_slot_of(&app, entity),
                expected_instance(&app, animator_of(&app, entity))
            );
        }

        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        stop_blend_of(&mut app, entity, ms(1000));
        run(&mut app, 2);
        assert_eq!(blend_weight_of(&app, entity), 0.375);
        // Already falling to 0: the fall goes on as it was, 0.0625 a frame.
        stop_blend_of(&mut app, entity, ms(250));
        assert_eq!(blend_weight_of(&app, entity), 0.3125);
        app.update();
        assert_eq!(blend_weight_of(&app, entity), 0.25);
        // `blend` holds it again, still falling to 0, where it now stays.
        blend_to(&mut app, entity, &run_clip, 0.0, ms(250));
        assert_eq!(blend_weight_of(&app, entity), 0.1875);
        run(&mut app, 6);
        assert_eq!(transitions_of(&app, entity).blend_clip(), Some(&run_clip));
        assert_eq!(blend_weight_of(&app, entity), 0.0);
        stop_blend_of(&mut app, entity, ms(250));
        assert_eq!(transitions_of(&app, entity).blend_clip(), None);
        assert_fading(&app, entity, false);

        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        stop_blend_of(&mut app, entity, ms(1000));
        stop_blend_of(&mut app, entity, Duration::ZERO);
        assert_eq!(transitions_of(&app, entity).blend_clip(), None);
        assert_fading(&app, entity, false);
    }

    #[test]
    fn a_blended_clip_removed_and_added_again_hides_then_returns_at_its_weight() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let (root, mesh) = root_with_mesh(&mut app, &walk);
        blend_to(&mut app, root, &run_clip, 0.5, Duration::ZERO);
        app.update();

        app.world_mut()
            .resource_mut::<Assets<VatAnimationClip>>()
            .remove(&run_clip);
        // Asset events reach the plugin a frame later.
        run(&mut app, 2);
        assert_eq!(transitions_of(&app, root).blend_clip(), Some(&run_clip));
        assert_eq!(blend_weight_of(&app, root), 0.0);
        assert_eq!(weight_now(&app, mesh), 0.0);

        load(&mut app, &run_clip, 8);
        run(&mut app, 2);
        assert_eq!(blend_weight_of(&app, root), 0.5);
        assert_eq!(weight_now(&app, mesh), 0.5);
        assert_eq!(blend_slot_of(&app, mesh).outgoing.start_frame, 8);
    }

    /// The weight of `frame` in a frozen slot.
    fn frozen_share(slot: &VatBlendInstance, frame: u32) -> f32 {
        [
            (slot.frozen_frame_a, 1.0 - slot.frozen_mix),
            (slot.frozen_frame_b, slot.frozen_mix),
        ]
        .iter()
        .filter(|(f, _)| *f == frame)
        .map(|(_, w)| w)
        .sum()
    }

    #[test]
    fn interrupting_a_fade_out_of_a_blend_not_resolved_yet_freezes_what_it_showed() {
        for (loaded, weight) in [(false, 0.5), (false, 1.0), (true, 0.5)] {
            let mut app = post_update_app(false);
            let [walk, run_clip, jump] = still_clips(&mut app);
            let blended = if loaded { run_clip } else { missing_clip(&app) };
            let animator = animator(&mut app, &walk).with_speed(0.0).with_elapsed(0.5);
            let entity = spawn(&mut app, animator);
            blend_to(&mut app, entity, &blended, weight, Duration::ZERO);
            let walk_frame =
                nearest_frame(&expected_instance(&app, animator_of(&app, entity)), 0.0);

            // After `VatSystems`, so the blend's pose is left to the next frame's sync.
            app.world_mut().resource_mut::<PostUpdateFade>().0 = Some((jump, ms(1000)));
            app.update();
            // Before it, one frame into that fade: jump (frame 33) at 0.125.
            fade_to(&mut app, entity, &walk, ms(1000));
            let slot = blend_slot_of(&app, entity);
            assert_eq!(slot.frozen, 1);
            let expected = if loaded {
                // Walk and run (frame 17) at 0.4375 each; jump is the lightest and is dropped.
                [(walk_frame, 0.5), (17, 0.5)]
            } else {
                [(walk_frame, 0.875), (33, 0.125)]
            };
            for (frame, share) in expected {
                assert!(
                    (frozen_share(&slot, frame) - share).abs() < 1e-5,
                    "loaded {loaded}, weight {weight}: frame {frame} is not at {share} in {slot:?}"
                );
            }
        }
    }

    #[test]
    fn a_blend_of_two_clips_that_are_not_loaded_waits_for_both() {
        let mut app = app();
        let walk = missing_clip(&app);
        let late = missing_clip(&app);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &late, 0.5, ms(250));
        app.update();

        load(&mut app, &late, 8);
        for _ in 0..3 {
            app.update();
            assert_eq!(
                blend_weight_of(&app, entity),
                0.0,
                "the animator's clip is missing"
            );
            assert_eq!(blend_slot_of(&app, entity).weight_rate, 0.0);
        }

        load(&mut app, &walk, 0);
        let mut frames = 0;
        while blend_weight_of(&app, entity) == 0.0 {
            assert!(frames < 3, "the weight never started to rise");
            frames += 1;
            app.update();
        }
        assert_eq!(blend_weight_of(&app, entity), 0.25);
        app.update();
        assert_eq!(weight_now(&app, entity), 0.5);
    }

    #[test]
    fn play_during_a_blend_being_stopped_fades_out_of_the_pose_on_screen() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        stop_blend_of(&mut app, entity, ms(1000));
        app.update();
        let live = blend_slot_of(&app, entity);

        fade_to(&mut app, entity, &jump, ms(1000));
        let t = now(&app).elapsed_secs_wrapped();
        let transitions = transitions_of(&app, entity);
        assert!(transitions.is_fading());
        assert_eq!(transitions.blend_clip(), None);
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.frozen, 1);
        assert_eq!(weight_now(&app, entity), 1.0);
        assert!((pose(&slot, t) - pose(&live, t)).abs() <= 0.5 + 1e-3);
    }

    #[test]
    fn switching_the_animator_clip_directly_keeps_a_blend_being_stopped_until_it_ends() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        stop_blend_of(&mut app, entity, ms(500));

        frame_with(&mut app, entity, move |mut animator, _, time| {
            animator.play(jump, time)
        });
        for weight in [0.375, 0.25, 0.125] {
            assert_eq!(transitions_of(&app, entity).blend_clip(), Some(&run_clip));
            let slot = blend_slot_of(&app, entity);
            assert_eq!(slot.current.start_frame, 16);
            assert_eq!(slot.outgoing.start_frame, 8);
            assert_eq!(weight_now(&app, entity), weight);
            app.update();
        }
        assert_eq!(transitions_of(&app, entity).blend_clip(), None);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    #[test]
    fn play_during_a_blend_on_a_paused_animator_fades_out_the_still_pose() {
        for weight in [0.5, 1.0] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let jump = clip(&mut app, 16, 8, true);
            let animator = animator(&mut app, &walk).paused();
            let entity = spawn(&mut app, animator);
            blend_to(&mut app, entity, &run_clip, weight, Duration::ZERO);
            run(&mut app, 2);
            let live = blend_slot_of(&app, entity);
            assert_eq!((live.current.rate, live.outgoing.rate), (0.0, 0.0));

            fade_to(&mut app, entity, &jump, ms(1000));
            let t = now(&app).elapsed_secs_wrapped();
            let slot = blend_slot_of(&app, entity);
            assert!(animator_of(&app, entity).is_playing());
            assert!(slot.current.rate > 0.0, "the new clip plays");
            assert!(transitions_of(&app, entity).is_fading());
            assert_eq!(weight_now(&app, entity), 1.0);
            if weight == 1.0 {
                assert_eq!(slot.frozen, 0);
                assert_eq!(slot.outgoing.start_frame, 8, "the blended clip fades out");
                assert_eq!(slot.outgoing.rate, 0.0, "still, as it was when paused");
            } else {
                assert_eq!(slot.frozen, 1);
                for frame in [&live.current, &live.outgoing].map(|data| nearest_frame(data, t)) {
                    assert_eq!(frozen_share(&slot, frame), 0.5, "{slot:?}");
                }
            }
            app.update();
            assert_eq!(weight_now(&app, entity), 0.875, "weight {weight}");
            assert_eq!(blend_slot_of(&app, entity).outgoing.rate, 0.0);
        }
    }

    #[test]
    fn a_pose_carried_over_while_the_animator_is_paused_stays_still() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let late = missing_clip(&app);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        // Walk plays on at full weight while the fade waits for its clip.
        fade_to(&mut app, entity, &late, ms(1000));
        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.pause(time)
        });

        fade_to(&mut app, entity, &run_clip, ms(1000));
        for _ in 0..3 {
            let slot = blend_slot_of(&app, entity);
            assert_eq!(slot.outgoing.start_frame, 0, "walk fades out");
            assert_eq!(slot.outgoing.rate, 0.0, "still, as it was when paused");
            assert!(slot.current.rate > 0.0, "the new clip plays");
            app.update();
        }
        assert!(weight_now(&app, entity) < 1.0, "the fade runs");
    }

    #[test]
    fn blending_the_same_target_every_frame_arrives_on_time() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        for frame in 0..10 {
            blend_to(&mut app, entity, &run_clip, 1.0, ms(1000));
            let expected = (0.125 * frame as f32).min(1.0);
            assert_eq!(blend_weight_of(&app, entity), expected, "frame {frame}");
            assert!((weight_now(&app, entity) - expected).abs() < 1e-6);
        }
        assert_eq!(active_fades(&app), 0);
    }

    #[test]
    fn stopping_every_frame_drops_the_blend_on_time() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        for expected in [0.5, 0.375, 0.25, 0.125] {
            stop_blend_of(&mut app, entity, ms(500));
            assert_eq!(blend_weight_of(&app, entity), expected);
        }
        stop_blend_of(&mut app, entity, ms(500));
        assert_eq!(transitions_of(&app, entity).blend_clip(), None);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
    }

    #[test]
    fn an_animator_replaced_in_place_does_not_pass_on_its_fade_or_blend() {
        for blend in [true, false] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let (root, mesh) = root_with_mesh(&mut app, &walk);
            if blend {
                blend_to(&mut app, root, &run_clip, 0.5, Duration::ZERO);
            } else {
                fade_to(&mut app, root, &run_clip, ms(1000));
            }
            // Plays the clip the fade leads into, so only the replacement can end it.
            let fresh = animator(&mut app, &run_clip);
            app.world_mut().entity_mut(root).insert(fresh);
            app.update();
            let transitions = transitions_of(&app, root);
            assert!(!transitions.is_fading(), "blend: {blend}");
            assert_eq!(transitions.blend_clip(), None, "blend: {blend}");
            assert_eq!(
                plain_slot_of(&app, mesh),
                expected_instance(&app, animator_of(&app, root))
            );
            assert_eq!(active_fades(&app), 0);

            // One started on the next animator before `PostUpdate` stays.
            let fresh = animator(&mut app, &walk);
            app.world_mut().entity_mut(root).insert(fresh);
            blend_to(&mut app, root, &run_clip, 0.5, Duration::ZERO);
            assert_eq!(transitions_of(&app, root).blend_clip(), Some(&run_clip));
            assert_eq!(weight_now(&app, mesh), 0.5);
        }
    }

    #[test]
    fn a_linked_mesh_that_gets_its_own_animator_leaves_the_blend_of_its_root() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let (root, mesh) = root_with_mesh(&mut app, &walk);
        blend_to(&mut app, root, &run_clip, 0.5, Duration::ZERO);
        // Past the frame that revisits a mesh whose material was just swapped.
        app.update();
        assert_fading(&app, mesh, true);

        let own = animator(&mut app, &walk).with_speed(0.5);
        app.world_mut().entity_mut(mesh).insert(own);
        app.update();
        assert_eq!(
            plain_slot_of(&app, mesh),
            expected_instance(&app, animator_of(&app, mesh))
        );
        assert_eq!(transitions_of(&app, root).blend_clip(), Some(&run_clip));
    }

    #[test]
    fn an_animator_inserted_where_a_blend_waits_puts_its_meshes_on_the_blend_material() {
        // The animator its own mesh, and a root with a linked mesh.
        for linked in [false, true] {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let (source, mesh) = if linked {
                root_with_mesh(&mut app, &walk)
            } else {
                let animator = animator(&mut app, &walk);
                let entity = spawn(&mut app, animator);
                (entity, entity)
            };
            app.world_mut().entity_mut(source).remove::<VatAnimator>();
            app.update();
            // Blended with another animator's state while this one has none.
            let (time, other) = (now(&app), animator(&mut app, &walk));
            app.world_mut()
                .get_mut::<VatTransitions>(source)
                .unwrap()
                .blend(&other, run_clip.clone(), 0.5, Duration::ZERO, &time);
            app.update();
            assert_fading(&app, mesh, false);

            let animator = animator(&mut app, &walk);
            app.world_mut().entity_mut(source).insert(animator);
            app.update();
            let slot = blend_slot_of(&app, mesh);
            assert_eq!(
                slot.current,
                expected_instance(&app, animator_of(&app, source)),
                "linked: {linked}"
            );
            assert_eq!(slot.outgoing.start_frame, 8);
            assert_eq!(weight_now(&app, mesh), 0.5);
        }
    }

    #[test]
    fn the_blended_clip_becomes_the_animator_clip_without_a_restart() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 1.0, Duration::ZERO);
        run(&mut app, 2);
        let live = blend_slot_of(&app, entity);

        let next = run_clip.clone();
        frame_with(
            &mut app,
            entity,
            move |mut animator, mut transitions, time| {
                let elapsed = transitions.blend_elapsed(time).unwrap();
                transitions.play(&mut animator, next, ms(500), time);
                animator.seek(elapsed, time);
            },
        );
        let start = now(&app).elapsed_secs();
        let t = now(&app).elapsed_secs_wrapped();
        let slot = blend_slot_of(&app, entity);
        assert_eq!(animator_of(&app, entity).current_clip(), &run_clip);
        assert_eq!(slot.current.start_frame, 8);
        let run_at = progress(&app, &live.outgoing);
        assert!(
            same_cycle(progress(&app, &slot.current), run_at),
            "no restart"
        );
        assert!((pose(&slot, t) - pose(&live, t)).abs() < 1e-3, "no jump");

        run(&mut app, 4);
        assert_eq!(
            plain_slot_of(&app, entity),
            expected_instance(&app, animator_of(&app, entity))
        );
        let plain = plain_slot_of(&app, entity);
        assert!(same_cycle(
            progress(&app, &plain),
            run_at + now(&app).elapsed_secs() - start
        ));
    }

    #[test]
    fn editing_the_plain_material_reaches_the_blend_material_and_keeps_its_slots() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        let (buffer, slot) = (blend_buffer_of(&app, entity), blend_slot_of(&app, entity));

        let plain = app.world().get::<VatFadingFrom>(entity).unwrap().0.clone();
        let red = Color::srgb(1.0, 0.0, 0.0);
        app.world_mut()
            .resource_mut::<Assets<VatStandardMaterial>>()
            .get_mut(&plain)
            .unwrap()
            .base
            .base_color = red;
        // Asset events reach the plugin a frame later.
        run(&mut app, 2);
        let material = &app
            .world()
            .get::<MeshMaterial3d<VatBlendMaterial>>(entity)
            .unwrap()
            .0;
        let blend = app
            .world()
            .resource::<Assets<VatBlendMaterial>>()
            .get(material)
            .unwrap();
        assert_eq!(blend.base.base_color, red);
        assert_eq!(blend.extension.instance, buffer, "the same slot buffer");
        assert_eq!(blend_slot_of(&app, entity), slot);
    }

    #[test]
    fn an_instant_blend_on_a_paused_animator_holds_the_first_frame_at_its_weight() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk).paused();
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        let slot = blend_slot_of(&app, entity);
        assert_eq!(slot.outgoing.start_frame, 8);
        assert_eq!((slot.outgoing.rate, slot.weight_rate), (0.0, 0.0));
        assert!(same_cycle(progress(&app, &slot.outgoing), 0.0));
        assert_eq!(weight_now(&app, entity), 0.5);
        run(&mut app, 3);
        assert_eq!(blend_slot_of(&app, entity), slot);
        assert_eq!(blend_weight_of(&app, entity), 0.5);
    }

    /// Whether `Assets<ShaderBuffer>` was modified in the last frame.
    #[derive(Resource, Default)]
    struct BuffersTouched(bool);

    /// `app()` that records whether each frame modified a slot buffer.
    fn buffer_tracking_app() -> App {
        let mut app = app();
        app.init_resource::<BuffersTouched>().add_systems(
            Last,
            |buffers: Res<Assets<ShaderBuffer>>, mut touched: ResMut<BuffersTouched>| {
                touched.0 = buffers.is_changed();
            },
        );
        app
    }

    fn buffers_touched(app: &App) -> bool {
        app.world().resource::<BuffersTouched>().0
    }

    #[test]
    fn blending_the_same_weight_every_frame_uploads_nothing_once_it_rests() {
        let mut app = buffer_tracking_app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        for frame in 0..8 {
            blend_to(&mut app, entity, &run_clip, 0.5, ms(250));
            // Rising until frame 2, which pins the weight and so writes its slot.
            if frame > 2 {
                assert!(!buffers_touched(&app), "frame {frame}");
            }
        }
        assert_eq!(weight_now(&app, entity), 0.5);
    }

    #[test]
    fn blending_the_same_ramp_every_frame_uploads_nothing_while_it_moves() {
        let mut app = buffer_tracking_app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 1.0, ms(1000));
        assert!(buffers_touched(&app), "the blend starts");
        for frame in 1..6 {
            blend_to(&mut app, entity, &run_clip, 1.0, ms(1000));
            assert!(!buffers_touched(&app), "frame {frame}");
            assert_eq!(weight_now(&app, entity), 0.125 * frame as f32);
        }
    }

    #[test]
    fn a_new_blend_weight_still_uploads_the_slot() {
        let mut app = buffer_tracking_app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        assert!(!buffers_touched(&app));

        blend_to(&mut app, entity, &run_clip, 0.25, Duration::ZERO);
        assert!(buffers_touched(&app));
        assert_eq!(weight_now(&app, entity), 0.25);
    }

    #[test]
    fn blend_target_is_the_weight_asked_for() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let late = missing_clip(&app);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        let target = |app: &App| transitions_of(app, entity).blend_target();
        assert_eq!(target(&app), None);

        blend_to(&mut app, entity, &run_clip, 0.7, ms(500));
        assert_eq!(target(&app), Some(0.7), "moving to it");
        run(&mut app, 5);
        assert_eq!(target(&app), Some(0.7), "resting at it");
        blend_to(&mut app, entity, &run_clip, f32::NAN, ms(500));
        assert_eq!(target(&app), Some(0.0), "as clamped");

        blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
        stop_blend_of(&mut app, entity, ms(500));
        assert_eq!(target(&app), Some(0.0), "being stopped");
        run(&mut app, 5);
        assert_eq!(target(&app), None, "dropped");

        blend_to(&mut app, entity, &late, 0.5, ms(500));
        assert_eq!(target(&app), Some(0.5), "shown or not");
        fade_to(&mut app, entity, &run_clip, ms(500));
        assert_eq!(target(&app), None, "a fade");
    }

    #[test]
    fn outgoing_clip_is_the_clip_a_fade_plays_out() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        let outgoing = |app: &App| transitions_of(app, entity).outgoing_clip().cloned();
        assert_eq!(outgoing(&app), None);

        fade_to(&mut app, entity, &run_clip, ms(1000));
        assert_eq!(outgoing(&app), Some(walk.clone()));
        app.update();
        fade_to(&mut app, entity, &jump, ms(1000));
        assert_eq!(outgoing(&app), None, "a frozen pose");

        blend_to(&mut app, entity, &run_clip, 1.0, Duration::ZERO);
        assert_eq!(outgoing(&app), None, "a blend");
        let next = walk.clone();
        frame_with(
            &mut app,
            entity,
            move |mut animator, mut transitions, time| {
                transitions.play(&mut animator, next, ms(1000), time);
                assert_eq!(transitions.outgoing_clip(), None, "not resolved yet");
            },
        );
        assert_eq!(outgoing(&app), Some(run_clip), "the blended clip plays out");
    }

    // ---------- transitions on every animator ----------

    #[test]
    fn an_animator_in_a_world_without_the_plugin_gets_transitions() {
        let mut world = World::new();
        let entity = world.spawn(VatAnimator::default()).id();
        assert!(world.get::<VatTransitions>(entity).is_some());
    }

    #[test]
    fn an_animator_spawned_alone_gets_transitions() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let material = std_material(&mut app);
        let entity = app
            .world_mut()
            .spawn((animator, MeshMaterial3d(material)))
            .id();
        run(&mut app, 2);
        assert!(has::<VatTransitions>(&app, entity));

        fade_to(&mut app, entity, &run_clip, ms(1000));
        assert!(transitions_of(&app, entity).is_fading());
        assert_eq!(blend_slot_of(&app, entity).outgoing.start_frame, 0);
    }

    #[test]
    fn a_crowd_changed_every_frame_without_fades_costs_the_blend_systems_nothing() {
        /// The slot buffers modified in the last frame.
        #[derive(Resource, Default)]
        struct Modified(Vec<AssetId<ShaderBuffer>>);
        let mut app = app();
        app.init_resource::<Modified>().add_systems(
            Last,
            |mut events: MessageReader<AssetEvent<ShaderBuffer>>,
             mut modified: ResMut<Modified>| {
                modified.0 = events
                    .read()
                    .filter_map(|event| match event {
                        AssetEvent::Modified { id } => Some(*id),
                        _ => None,
                    })
                    .collect();
            },
        );
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let material = std_material(&mut app);
        let base = animator(&mut app, &walk);
        let crowd: Vec<Entity> = (0..64)
            .map(|_| {
                let mesh = MeshMaterial3d(material.clone());
                app.world_mut().spawn((base.clone(), mesh)).id()
            })
            .collect();
        // One held blend among them, at rest.
        let blending = spawn_on(&mut app, base.clone(), &material);
        blend_to(&mut app, blending, &run_clip, 0.5, Duration::ZERO);
        run(&mut app, 2);
        let blend_buffer = blend_buffer_of(&app, blending).id();
        let plain_buffer = plain_buffer_of(&app, crowd[0]).id();

        // Every member of the crowd changes speed every frame.
        app.add_systems(
            Update,
            move |time: Res<Time>, mut animators: Query<(Entity, &mut VatAnimator)>| {
                for (entity, mut animator) in &mut animators {
                    if entity != blending {
                        let speed = animator.speed() + 0.125;
                        animator.set_speed(speed, &time);
                    }
                }
            },
        );
        for frame in 0..3 {
            app.update();
            let modified = &app.world().resource::<Modified>().0;
            assert!(
                modified.contains(&plain_buffer),
                "frame {frame}: the crowd moved"
            );
            assert!(!modified.contains(&blend_buffer), "frame {frame}");
            assert_eq!(active_fades(&app), 0);
            assert!(app.world().resource::<FinishedTransitions>().0.is_empty());
            for &member in &crowd {
                assert!(!transitions_of(&app, member).tracked);
                assert_eq!(
                    plain_slot_of(&app, member),
                    expected_instance(&app, animator_of(&app, member))
                );
            }
        }
    }

    #[test]
    fn transitions_without_a_fade_or_blend_take_two_words() {
        // On every animator, so a crowd pays for the layer only where there is one.
        assert_eq!(size_of::<VatTransitions>(), 2 * size_of::<usize>());
    }

    #[test]
    fn transitions_removed_and_added_again_fade_again() {
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let (root, mesh) = root_with_mesh(&mut app, &walk);
        blend_to(&mut app, root, &run_clip, 0.5, Duration::ZERO);

        app.world_mut().entity_mut(root).remove::<VatTransitions>();
        run(&mut app, 2);
        assert!(!has::<VatTransitions>(&app, root), "not added back");
        assert_eq!(
            plain_slot_of(&app, mesh),
            expected_instance(&app, animator_of(&app, root))
        );

        app.world_mut()
            .entity_mut(root)
            .insert(VatTransitions::new());
        fade_to(&mut app, root, &run_clip, ms(1000));
        assert_eq!(blend_slot_of(&app, mesh).outgoing.start_frame, 0);
        assert_eq!(weight_now(&app, mesh), 1.0);
    }

    // ---------- `VatPlayback` ----------

    #[test]
    fn vat_playback_plays_blends_and_stops_like_vat_transitions() {
        type Step = fn(&mut App, Entity, Entity, &Handle<VatAnimationClip>);
        let steps: [Step; 3] = [
            |app, through, separately, clip| {
                let time = now(app);
                let mut query = app.world_mut().query::<VatPlayback>();
                let mut item = query.get_mut(app.world_mut(), through).unwrap();
                item.play(clip.clone(), ms(500), &time);
                let mut query = app
                    .world_mut()
                    .query::<(&mut VatAnimator, &mut VatTransitions)>();
                let (mut animator, mut transitions) =
                    query.get_mut(app.world_mut(), separately).unwrap();
                transitions.play(&mut animator, clip.clone(), ms(500), &time);
            },
            |app, through, separately, clip| {
                let time = now(app);
                let mut query = app.world_mut().query::<VatPlayback>();
                let mut item = query.get_mut(app.world_mut(), through).unwrap();
                item.blend(clip.clone(), 0.5, ms(250), &time)
                    .set_speed(2.0, &time);
                let mut query = app
                    .world_mut()
                    .query::<(&VatAnimator, &mut VatTransitions)>();
                let (animator, mut transitions) =
                    query.get_mut(app.world_mut(), separately).unwrap();
                transitions
                    .blend(animator, clip.clone(), 0.5, ms(250), &time)
                    .set_speed(2.0, &time);
            },
            |app, through, separately, _| {
                let time = now(app);
                let mut query = app.world_mut().query::<VatPlayback>();
                let mut item = query.get_mut(app.world_mut(), through).unwrap();
                item.stop_blend(ms(250), &time);
                let mut transitions = app
                    .world_mut()
                    .get_mut::<VatTransitions>(separately)
                    .unwrap();
                transitions.stop_blend(ms(250), &time);
            },
        ];
        let mut app = app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let material = std_material(&mut app);
        // Spawned in one frame, so both animators are anchored alike.
        let [through, separately] = [(); 2].map(|_| {
            let mesh = MeshMaterial3d(material.clone());
            app.world_mut().spawn((animator.clone(), mesh)).id()
        });
        run(&mut app, 2);
        for (i, step) in steps.into_iter().enumerate() {
            step(&mut app, through, separately, &run_clip);
            for _ in 0..2 {
                app.update();
                let (a, b) = (
                    transitions_of(&app, through),
                    transitions_of(&app, separately),
                );
                assert_eq!(a.is_fading(), b.is_fading(), "step {i}");
                assert_eq!(a.blend_target(), b.blend_target(), "step {i}");
                assert_eq!(a.blend_speed(), b.blend_speed(), "step {i}");
                if has::<MeshMaterial3d<VatBlendMaterial>>(&app, through) {
                    assert_eq!(
                        blend_slot_of(&app, through),
                        blend_slot_of(&app, separately)
                    );
                }
            }
        }
        assert_eq!(transitions_of(&app, through).blend_clip(), None);
        assert_eq!(
            animator_of(&app, through).current_clip(),
            animator_of(&app, separately).current_clip()
        );
    }

    #[test]
    fn reading_through_vat_playback_marks_nothing_changed() {
        #[derive(Resource, Default)]
        struct Changes(usize);
        let mut app = app();
        app.init_resource::<Changes>()
            .add_systems(Update, |playback: Query<VatPlayback>| {
                // `Query<VatPlayback>` with `iter`, as a system that only reads would have it.
                for item in &playback {
                    let _ = (item.animator.current_clip(), item.transitions.is_fading());
                }
            })
            .add_systems(
                Update,
                |mut playback: Query<VatPlayback>, time: Res<Time>| {
                    for item in &mut playback {
                        let _ = (item.animator.elapsed(&time), item.transitions.blend_clip());
                    }
                },
            )
            // The read-only form, which runs in parallel with other readers.
            .add_systems(Update, |playback: Query<VatPlaybackReadOnly>| {
                for item in &playback {
                    let _ = (item.animator.speed(), item.transitions.blend_target());
                }
            })
            .add_systems(
                Last,
                |query: Query<(Ref<VatAnimator>, Ref<VatTransitions>)>,
                 mut changes: ResMut<Changes>| {
                    changes.0 = query
                        .iter()
                        .filter(|(a, t)| a.is_changed() || t.is_changed())
                        .count();
                },
            );
        let walk = clip(&mut app, 0, 8, true);
        let animator = animator(&mut app, &walk);
        spawn(&mut app, animator);
        run(&mut app, 2);
        assert_eq!(app.world().resource::<Changes>().0, 0);
    }

    // ---------- `VatTransitionFinished` ----------

    /// Every `VatTransitionFinished` with the app time of its frame, in trigger order.
    #[derive(Resource, Default)]
    struct TransitionsFinished(Vec<(Entity, Handle<VatAnimationClip>, f64)>);

    /// `app()` that records every `VatTransitionFinished`.
    fn finish_recording_app() -> App {
        let mut app = app();
        app.init_resource::<TransitionsFinished>().add_observer(
            |finished: On<VatTransitionFinished>,
             time: Res<Time>,
             mut log: ResMut<TransitionsFinished>| {
                let event = finished.event();
                log.0
                    .push((event.entity, event.clip.clone(), time.elapsed_secs_f64()));
            },
        );
        app
    }

    fn finished_transitions(app: &App) -> &[(Entity, Handle<VatAnimationClip>, f64)] {
        &app.world().resource::<TransitionsFinished>().0
    }

    #[test]
    fn a_fade_that_plays_out_triggers_one_event_on_the_frame_it_ends() {
        let mut app = finish_recording_app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(375));
        let end = now(&app).elapsed_secs_f64() + 0.375;

        run(&mut app, 2);
        assert!(finished_transitions(&app).is_empty());
        app.update();
        assert!(!transitions_of(&app, entity).is_fading());
        assert_eq!(
            finished_transitions(&app),
            [(entity, run_clip.clone(), end)]
        );
        run(&mut app, 4);
        assert_eq!(finished_transitions(&app).len(), 1);
    }

    #[test]
    fn a_fade_ended_any_other_way_triggers_nothing() {
        let cases = [
            "zero duration",
            "direct switch",
            "direct switch on its last frame",
            "another fade on its last frame",
            "a blend on its last frame",
            "outgoing clip removed",
            "animator removed",
            "animator replaced",
            "transitions removed",
            "blend stopped",
        ];
        for case in cases {
            let mut app = finish_recording_app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let jump = clip(&mut app, 16, 8, true);
            let animator = animator(&mut app, &walk);
            let entity = spawn(&mut app, animator.clone());
            if case == "blend stopped" {
                blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
                stop_blend_of(&mut app, entity, ms(250));
            } else {
                fade_to(&mut app, entity, &run_clip, ms(500));
            }
            app.update();
            // Frame 2 of a fade of four frames: the cases that end it early act now.
            let next = jump.clone();
            match case {
                "zero duration" => fade_to(&mut app, entity, &jump, Duration::ZERO),
                "direct switch" => frame_with(&mut app, entity, move |mut animator, _, time| {
                    animator.play(next, time)
                }),
                "outgoing clip removed" => {
                    app.world_mut()
                        .resource_mut::<Assets<VatAnimationClip>>()
                        .remove(&walk);
                }
                "animator removed" => {
                    app.world_mut().entity_mut(entity).remove::<VatAnimator>();
                }
                "animator replaced" => {
                    app.world_mut().entity_mut(entity).insert(animator);
                }
                "transitions removed" => {
                    app.world_mut()
                        .entity_mut(entity)
                        .remove::<VatTransitions>();
                }
                _ => app.update(),
            }
            app.update();
            // Frame 4, on which its weight reaches 0: the cases that take its place act now.
            let next = jump.clone();
            let last = now(&app).elapsed_secs_f64() + 0.125;
            match case {
                "direct switch on its last frame" => {
                    frame_with(&mut app, entity, move |mut animator, _, time| {
                        animator.play(next, time)
                    })
                }
                "another fade on its last frame" => fade_to(&mut app, entity, &jump, ms(500)),
                "a blend on its last frame" => {
                    blend_to(&mut app, entity, &jump, 0.5, Duration::ZERO)
                }
                _ => app.update(),
            }
            run(&mut app, 8);
            // Nothing, but for the whole fade to jump that took its place.
            let expected = match case {
                "another fade on its last frame" => vec![(entity, jump, last + 0.5)],
                _ => vec![],
            };
            assert_eq!(finished_transitions(&app), expected, "{case}");
        }
    }

    #[test]
    fn a_fade_played_from_the_finish_observer_shows_from_the_next_frame_whole() {
        #[derive(Resource)]
        struct Next(Handle<VatAnimationClip>);
        let mut app = finish_recording_app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let jump = clip(&mut app, 16, 8, true);
        app.insert_resource(Next(jump.clone())).add_observer(
            |finished: On<VatTransitionFinished>,
             next: Res<Next>,
             time: Res<Time>,
             mut playback: Query<VatPlayback>| {
                let mut item = playback.get_mut(finished.entity).unwrap();
                item.play(next.0.clone(), ms(1000), &time);
            },
        );
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(250));
        app.update();

        app.update();
        assert_eq!(finished_transitions(&app).len(), 1, "the fade to run ended");
        assert_eq!(animator_of(&app, entity).current_clip(), &jump);
        assert_eq!(
            plain_slot_of(&app, entity).start_frame,
            8,
            "the frame of the event shows run alone"
        );
        assert_eq!(
            transitions_of(&app, entity).outgoing_weight(&now(&app)),
            1.0
        );

        app.update();
        let slot = blend_slot_of(&app, entity);
        assert_eq!(
            (slot.outgoing.start_frame, slot.current.start_frame),
            (8, 16)
        );
        assert_eq!(weight_now(&app, entity), 0.875, "a whole fade, a frame in");
        run(&mut app, 8);
        assert_eq!(finished_transitions(&app).len(), 2, "and it finishes too");
    }

    #[test]
    fn fades_ending_together_each_trigger_their_own_event() {
        let mut app = finish_recording_app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let material = std_material(&mut app);
        let animator = animator(&mut app, &walk);
        let members: Vec<Entity> = (0..5)
            .map(|_| {
                let mesh = MeshMaterial3d(material.clone());
                app.world_mut().spawn((animator.clone(), mesh)).id()
            })
            .collect();
        run(&mut app, 2);
        for &member in &members {
            let clip = run_clip.clone();
            let edit: Edit = Box::new(move |mut animator, mut transitions, time| {
                transitions.play(&mut animator, clip, ms(250), time)
            });
            app.world_mut()
                .resource_mut::<Edits>()
                .0
                .push((member, edit));
        }
        app.update();
        run(&mut app, 2);
        let mut entities: Vec<Entity> = finished_transitions(&app).iter().map(|e| e.0).collect();
        entities.sort_unstable();
        let mut expected = members.clone();
        expected.sort_unstable();
        assert_eq!(entities, expected);
        let time = now(&app).elapsed_secs_f64();
        assert!(
            finished_transitions(&app)
                .iter()
                .all(|(_, clip, at)| *clip == run_clip && *at == time)
        );
    }

    #[test]
    fn a_fade_and_its_one_shot_ending_together_report_the_fade_first() {
        #[derive(Resource, Default)]
        struct Order(Vec<&'static str>);
        let mut app = finish_recording_app();
        app.init_resource::<Order>()
            .add_observer(|_: On<VatTransitionFinished>, mut order: ResMut<Order>| {
                order.0.push("transition")
            })
            .add_observer(|_: On<VatClipFinished>, mut order: ResMut<Order>| order.0.push("clip"));
        let walk = clip(&mut app, 0, 8, true);
        let once = clip(&mut app, 8, 4, false); // 0.5 s
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &once, ms(500));

        run(&mut app, 3);
        assert!(app.world().resource::<Order>().0.is_empty());
        app.update();
        assert_eq!(app.world().resource::<Order>().0, ["transition", "clip"]);
    }

    #[test]
    fn a_fade_that_waited_for_its_clip_finishes_once_when_it_plays_out() {
        let mut app = finish_recording_app();
        let walk = clip(&mut app, 0, 8, true);
        let late = missing_clip(&app);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &late, ms(500));
        run(&mut app, 6);
        assert!(finished_transitions(&app).is_empty(), "still waiting");

        load(&mut app, &late, 8);
        let mut frames = 0;
        while transitions_of(&app, entity).is_fading() {
            assert!(finished_transitions(&app).is_empty());
            assert!(frames < 8, "the fade never ended");
            frames += 1;
            app.update();
        }
        let end = now(&app).elapsed_secs_f64();
        assert_eq!(finished_transitions(&app), [(entity, late.clone(), end)]);
        run(&mut app, 4);
        assert_eq!(finished_transitions(&app).len(), 1);
    }

    #[test]
    fn a_fade_paused_and_resumed_finishes_once_when_it_plays_out() {
        let mut app = finish_recording_app();
        let walk = clip(&mut app, 0, 8, true);
        let run_clip = clip(&mut app, 8, 8, true);
        let animator = animator(&mut app, &walk);
        let entity = spawn(&mut app, animator);
        fade_to(&mut app, entity, &run_clip, ms(500));
        let start = now(&app).elapsed_secs_f64();
        app.update();
        // Paused at weight 0.5 for four frames, then the second half of the fade.
        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.pause(time)
        });
        run(&mut app, 3);
        frame_with(&mut app, entity, |mut animator, _, time| {
            animator.resume(time)
        });
        assert!(finished_transitions(&app).is_empty());
        run(&mut app, 2);
        assert_eq!(
            finished_transitions(&app),
            [(entity, run_clip, start + 1.0)]
        );
        run(&mut app, 4);
        assert_eq!(finished_transitions(&app).len(), 1);
    }

    #[test]
    fn transitions_replaced_in_place_leave_no_deadline_behind() {
        let cases = [
            "inserted again",
            "assigned",
            "assigned while a blend rests",
            "assigned, then a new fade",
            "copied while fading",
        ];
        for case in cases {
            let mut app = app();
            let walk = clip(&mut app, 0, 8, true);
            let run_clip = clip(&mut app, 8, 8, true);
            let animator = animator(&mut app, &walk);
            let entity = spawn(&mut app, animator);
            if case == "assigned while a blend rests" {
                blend_to(&mut app, entity, &run_clip, 0.5, Duration::ZERO);
            } else {
                fade_to(&mut app, entity, &run_clip, ms(500));
            }
            let mut copy = None;
            match case {
                "inserted again" => {
                    app.world_mut()
                        .entity_mut(entity)
                        .insert(VatTransitions::new());
                    app.update();
                }
                "assigned" | "assigned while a blend rests" => {
                    frame_with(&mut app, entity, |_, mut transitions, _| {
                        *transitions = VatTransitions::new();
                    });
                }
                "assigned, then a new fade" => {
                    frame_with(&mut app, entity, |mut animator, mut transitions, time| {
                        *transitions = VatTransitions::new();
                        transitions.play(&mut animator, walk, ms(1000), time);
                    });
                }
                _ => {
                    copy = Some(app.world_mut().entity_mut(entity).clone_and_spawn());
                    app.update();
                }
            }
            let moving = match case {
                "assigned, then a new fade" => 1,
                "copied while fading" => 2,
                _ => 0,
            };
            assert_eq!(active_fades(&app), moving, "{case}: the frame it is seen");
            for entity in [Some(entity), copy].into_iter().flatten() {
                let transitions = transitions_of(&app, entity);
                let deadline = transitions.fade.as_deref().and_then(Fade::end_time);
                assert_eq!(
                    app.world()
                        .resource::<ActiveFades>()
                        .0
                        .get(&entity)
                        .copied(),
                    deadline,
                    "{case}"
                );
                assert_eq!(transitions.tracked, deadline.is_some(), "{case}");
            }
            // Past every deadline, nothing is left to visit.
            run(&mut app, 10);
            assert_eq!(active_fades(&app), 0, "{case}");
        }
    }
}
