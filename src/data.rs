use bevy::{
    ecs::{lifecycle::HookContext, world::DeferredWorld},
    platform::sync::atomic::{AtomicU64, Ordering},
    prelude::*,
    render::render_resource::ShaderType,
};

use crate::asset::{RemapInfo, VatAnimationClip};

/// Internal marker component indicating the entity's material has been swapped
/// and the shader buffer is ready.
#[derive(Component)]
pub struct VatMaterialReady;

/// The `StandardMaterial` a VAT mesh was converted from, so it can be converted again
/// when its animator switches blending on or off.
///
/// Downstream crates will usually not need to access this, it's intended for internal use.
#[cfg(feature = "blending")]
#[derive(Component)]
pub struct VatSourceMaterial(pub Handle<StandardMaterial>);

/// Links a mesh entity to the `VatAnimator` that drives it, on an ancestor such as the glTF
/// scene root.
///
/// The mesh has no animator of its own; the plugin reads the source's. Control playback on the
/// source.
#[derive(Component, Debug)]
#[relationship(relationship_target = VatAnimatedMeshes)]
pub struct VatAnimatorOf(pub Entity);

/// The mesh entities driven by this entity's `VatAnimator`.
#[derive(Component, Debug)]
#[relationship_target(relationship = VatAnimatorOf)]
pub struct VatAnimatedMeshes(Vec<Entity>);

/// Triggered on the entity that owns a `VatAnimator` when playback of a non-looping clip reaches
/// its end, or its start when the speed is negative.
///
/// It fires once per playback run. [`VatAnimator::play`], [`VatAnimator::seek`] and inserting
/// the animator start a new run; pausing, resuming, changing the speed or writing the animator's
/// fields do not, so a finished clip does not finish again, even when such a change lands on the
/// frame playback reaches the end. The exception is reversing the direction after the end:
/// playback heads back toward the start and fires once more when it gets there.
///
/// A run that starts at or past the end (for example after seeking there) does not fire, nor
/// does a run replaced by `play` or `seek` before its finish was reported, so a finish handler
/// never overrides an explicit `play`. Looping clips and paused or zero-speed animators never
/// fire.
///
/// It is triggered on the entity holding the animator, not on the meshes linked to it.
#[derive(EntityEvent, Debug, Clone)]
pub struct VatClipFinished {
    /// The entity whose clip finished.
    pub entity: Entity,
    /// The clip that finished.
    pub clip: Handle<VatAnimationClip>,
}

/// Component to control the playback of a VAT animation on an entity.
/// Add this to an entity to automatically convert its material to a VAT material.
///
/// Playback state is stored as an anchor (a clip position at a point in time) so the GPU can
/// advance the animation on its own. Use the methods below to change playback; they re-anchor
/// at the current time so the animation continues smoothly from where it is.
///
/// With the `blending` feature, an animator can also blend a second clip over the first; see
/// [`VatAnimator::with_blending`].
#[derive(Debug, Clone, Default, Component, Reflect)]
#[require(Transform, Visibility)]
#[component(on_insert = anchor_on_insert)]
pub struct VatAnimator {
    /// Handle to the remapping info asset.
    pub remap_info: Handle<RemapInfo>,
    /// Handle to the VAT image texture.
    pub vat_texture: Handle<Image>,
    primary: VatLayer,
    /// Playback run id, renewed by `seek` (and so `play`) and on insert; `track_clip_finish`
    /// reports one finish per run.
    pub(crate) run: u64,
    /// Whether this animator's meshes use the blend-capable shader.
    #[cfg(feature = "blending")]
    blending: bool,
    /// The second layer blended over `primary`, if any.
    #[cfg(feature = "blending")]
    blend: Option<VatBlend>,
}

/// One clip layer of an animation being played, anchored in time so the GPU can advance it.
#[derive(Debug, Clone, Reflect)]
struct VatLayer {
    clip: Handle<VatAnimationClip>,
    speed: f32,
    is_playing: bool,
    /// Clip playback position in seconds at `anchor_time`.
    anchor_elapsed: f32,
    /// Elapsed app time in seconds that the anchor refers to; set when the component is added.
    anchor_time: Option<f64>,
}

impl Default for VatLayer {
    fn default() -> Self {
        Self {
            clip: Default::default(),
            speed: 1.,
            is_playing: true,
            anchor_elapsed: 0.,
            anchor_time: None,
        }
    }
}

impl VatLayer {
    fn effective_speed(&self) -> f32 {
        if self.is_playing { self.speed } else { 0. }
    }

    fn elapsed_at(&self, now: f64) -> f32 {
        let Some(anchor_time) = self.anchor_time else {
            return self.anchor_elapsed;
        };
        self.anchor_elapsed + ((now - anchor_time) * self.effective_speed() as f64) as f32
    }

    fn rebase(&mut self, now: f64) {
        self.anchor_elapsed = self.elapsed_at(now);
        self.anchor_time = Some(now);
    }

    fn seek(&mut self, seconds: f32, now: f64) {
        self.anchor_elapsed = seconds;
        self.anchor_time = Some(now);
    }

    fn set_playing(&mut self, playing: bool, now: f64) {
        self.rebase(now);
        self.is_playing = playing;
    }

    fn set_speed(&mut self, speed: f32, now: f64) {
        self.rebase(now);
        self.speed = speed;
    }

    fn instance_data(&self, clip: &VatAnimationClip, wrap_base: f64) -> VatInstanceData {
        let duration = clip.duration().filter(|d| *d > 0.).unwrap_or(1.) as f64;
        let speed = self.effective_speed() as f64;
        let anchor_time = self.anchor_time.unwrap_or(wrap_base);

        let mut offset =
            (self.anchor_elapsed as f64 + (wrap_base - anchor_time) * speed) / duration;
        if clip.looping {
            // Only the fractional cycle matters for a loop, and dropping the whole cycles keeps
            // the f32 offset precise however long the app has been running.
            offset = offset.rem_euclid(1.0);
        }

        VatInstanceData {
            start_frame: clip.start_frame,
            frame_count: clip.frame_count(),
            rate: (speed / duration) as f32,
            offset: offset as f32,
            looping: clip.looping as u32,
        }
    }

    fn finish_time(&self, clip: &VatAnimationClip) -> Option<f64> {
        if clip.looping || !self.is_playing || self.speed == 0. {
            return None;
        }
        let duration = clip.duration()? as f64;
        let anchor_time = self.anchor_time?;
        let target = if self.speed > 0.0 { duration } else { 0.0 };
        let remaining = (target - self.anchor_elapsed as f64) / self.speed as f64;
        (remaining > 0.0).then_some(anchor_time + remaining)
    }

    fn anchored_at_end(&self, clip: &VatAnimationClip, forward: bool) -> bool {
        match clip.duration() {
            Some(duration) if forward => self.anchor_elapsed >= duration,
            Some(_) => self.anchor_elapsed <= 0.0,
            None => false,
        }
    }
}

/// A second layer blended over the primary one, with a weight that ramps linearly on the GPU.
#[cfg(feature = "blending")]
#[derive(Debug, Clone, Reflect)]
struct VatBlend {
    layer: VatLayer,
    /// Weight of `layer` at `weight_anchor_time`, in `0..=1`.
    weight_anchor: f32,
    /// Change of the weight per second.
    weight_rate: f32,
    weight_anchor_time: f64,
}

#[cfg(feature = "blending")]
impl VatBlend {
    fn new(clip: Handle<VatAnimationClip>, elapsed: f32, weight: f32, now: f64) -> Self {
        Self {
            layer: VatLayer {
                clip,
                anchor_elapsed: elapsed,
                anchor_time: Some(now),
                ..default()
            },
            weight_anchor: weight.clamp(0., 1.),
            weight_rate: 0.,
            weight_anchor_time: now,
        }
    }

    fn weight_at(&self, now: f64) -> f32 {
        let weight =
            self.weight_anchor as f64 + (now - self.weight_anchor_time) * self.weight_rate as f64;
        weight.clamp(0., 1.) as f32
    }

    /// Ramps the weight from its value at `now` to `target` over `duration` seconds.
    fn fade(&mut self, target: f32, duration: f32, now: f64) {
        let target = target.clamp(0., 1.);
        let from = self.weight_at(now);
        self.weight_anchor_time = now;
        if duration > 0. {
            self.weight_anchor = from;
            self.weight_rate = (target - from) / duration;
        } else {
            self.weight_anchor = target;
            self.weight_rate = 0.;
        }
    }

    /// When a running fade reaches 0 or 1.
    fn end_time(&self) -> Option<f64> {
        let target = if self.weight_rate > 0. {
            1.
        } else if self.weight_rate < 0. {
            0.
        } else {
            return None;
        };
        let remaining = (target - self.weight_anchor as f64) / self.weight_rate as f64;
        Some(self.weight_anchor_time + remaining.max(0.))
    }
}

/// A playback run id never handed out before, so a replacing animator cannot reuse its
/// predecessor's.
fn next_run() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Anchors a newly inserted animator at the current time, including one that replaces an existing
/// animator, and starts a new playback run. A clone of an anchored animator keeps that anchor.
fn anchor_on_insert(mut world: DeferredWorld, context: HookContext) {
    let now = world.get_resource::<Time>().map(Time::elapsed_secs_f64);
    if let Some(mut animator) = world.get_mut::<VatAnimator>(context.entity) {
        animator.run = next_run();
        if animator.primary.anchor_time.is_none() {
            animator.primary.anchor_time = now;
        }
    }
}

impl VatAnimator {
    /// Creates an animator that starts playing `clip` at normal speed.
    pub fn new(
        remap_info: Handle<RemapInfo>,
        vat_texture: Handle<Image>,
        clip: Handle<VatAnimationClip>,
    ) -> Self {
        let mut animator = Self {
            remap_info,
            vat_texture,
            ..default()
        };
        animator.primary.clip = clip;
        animator
    }

    /// Sets the playback speed multiplier (1. is normal speed, negative plays backwards).
    pub fn with_speed(mut self, speed: f32) -> Self {
        self.primary.speed = speed;
        self
    }

    /// Starts playback this many seconds into the clip, e.g. to desynchronize a crowd.
    pub fn with_elapsed(mut self, seconds: f32) -> Self {
        self.primary.anchor_elapsed = seconds;
        self
    }

    /// Starts in the paused state.
    pub fn paused(mut self) -> Self {
        self.primary.is_playing = false;
        self
    }

    /// The clip currently being played.
    pub fn current_clip(&self) -> &Handle<VatAnimationClip> {
        &self.primary.clip
    }

    /// The playback speed multiplier.
    pub fn speed(&self) -> f32 {
        self.primary.speed
    }

    /// Whether the animation is currently playing.
    pub fn is_playing(&self) -> bool {
        self.primary.is_playing
    }

    /// Clip playback position in seconds. Not wrapped: looping clips keep counting up.
    pub fn elapsed(&self, time: &Time) -> f32 {
        self.primary.elapsed_at(time.elapsed_secs_f64())
    }

    /// Switches to `clip` and plays it from the start.
    ///
    /// To play a clip backwards from its end, set a negative speed and `seek` to its duration.
    pub fn play(&mut self, clip: Handle<VatAnimationClip>, time: &Time) {
        self.primary.clip = clip;
        self.primary.is_playing = true;
        self.seek(0., time);
    }

    /// Pauses playback at the current position.
    pub fn pause(&mut self, time: &Time) {
        self.primary.set_playing(false, time.elapsed_secs_f64());
    }

    /// Resumes playback from the current position.
    pub fn resume(&mut self, time: &Time) {
        self.primary.set_playing(true, time.elapsed_secs_f64());
    }

    /// Changes the playback speed without jumping to a different position.
    pub fn set_speed(&mut self, speed: f32, time: &Time) {
        self.primary.set_speed(speed, time.elapsed_secs_f64());
    }

    /// Jumps the player to `seconds` into the clip. This starts a new playback run, so a
    /// non-looping clip triggers [`VatClipFinished`] again when it reaches its end.
    pub fn seek(&mut self, seconds: f32, time: &Time) {
        self.primary.seek(seconds, time.elapsed_secs_f64());
        self.run = next_run();
    }

    /// Whether this animator's meshes need the blend-capable material variant.
    pub(crate) fn uses_blend_shader(&self) -> bool {
        #[cfg(feature = "blending")]
        return self.blending;
        #[cfg(not(feature = "blending"))]
        false
    }

    /// Builds the GPU data for this animator.
    ///
    /// The shader computes `globals.time * rate + offset`, where `globals.time` is the elapsed time
    /// wrapped by `Time::wrap_period`. `wrap_base` is the unwrapped minus the wrapped elapsed time;
    /// folding it into `offset` keeps playback continuous when the shader's time wraps.
    pub fn instance_data(&self, clip: &VatAnimationClip, wrap_base: f64) -> VatInstanceData {
        self.primary.instance_data(clip, wrap_base)
    }

    /// Elapsed app time in seconds at which a non-looping clip reaches its end
    /// (or its start, when playing backwards). `None` if it never finishes, or if the anchor is
    /// already there, as after seeking to the end.
    ///
    /// It is computed from the anchor alone, so it lies in the past once playback has passed the
    /// end without the animator being re-anchored. [`VatClipFinished`] tracks playback runs on
    /// top of it to fire once per run.
    ///
    /// Only the primary layer is tracked; a blend layer never finishes on its own.
    pub fn finish_time(&self, clip: &VatAnimationClip) -> Option<f64> {
        self.primary.finish_time(clip)
    }

    /// Whether the anchor is at or past the end of `clip` (its start unless `forward`): the
    /// point where `finish_time` stops reporting a time.
    pub(crate) fn anchored_at_end(&self, clip: &VatAnimationClip, forward: bool) -> bool {
        self.primary.anchored_at_end(clip, forward)
    }
}

/// Blending a second clip over the primary one. Requires the `blending` feature.
///
/// Every animator has a primary layer (the clip set with [`VatAnimator::play`] etc) and,
/// optionally, a blend layer with its own clip, position, speed and pause state. The two poses
/// are mixed by a weight (0 shows only the primary layer, 1 only the blend layer) that either
/// can be set manually by the CPU, or the GPU can ramp over time for timed crossfades.
///
/// To blend between two frames of the same clip, blend the clip over itself with two different
/// positions.
///
/// Blending only renders when it is enabled with [`with_blending`](Self::with_blending) or
/// [`set_blending`](Self::set_blending), which moves the animator's meshes to a variant of their
/// material compiled with the blend shader. Without it the blend layer is kept but not drawn.
#[cfg(feature = "blending")]
impl VatAnimator {
    /// Enables blending from the start; see [`set_blending`](Self::set_blending).
    pub fn with_blending(mut self) -> Self {
        self.blending = true;
        self
    }

    /// Enables or disables the blend-capable shader for this animator's meshes.
    ///
    /// Each change moves the meshes to another material, so prefer leaving it on for animators
    /// that blend often over toggling it around every blend.
    pub fn set_blending(&mut self, enabled: bool) {
        self.blending = enabled;
    }

    /// Whether this animator's meshes use the blend-capable shader.
    pub fn blending(&self) -> bool {
        self.blending
    }

    /// Blends `clip`, played from `elapsed` seconds, over the primary layer at a fixed `weight`.
    /// Replaces any existing blend layer.
    pub fn set_blend(
        &mut self,
        clip: Handle<VatAnimationClip>,
        elapsed: f32,
        weight: f32,
        time: &Time,
    ) {
        self.blend = Some(VatBlend::new(
            clip,
            elapsed,
            weight,
            time.elapsed_secs_f64(),
        ));
    }

    /// Crossfades from the current animation to `clip`, played from `elapsed` seconds, over
    /// `duration` seconds. When the fade completes, `clip` becomes the primary layer and the
    /// blend is cleared.
    ///
    /// Only two layers exist: if a blend is already running, whichever of its layers currently
    /// has more weight becomes the primary layer first, which can pop slightly mid-fade.
    pub fn crossfade_to(
        &mut self,
        clip: Handle<VatAnimationClip>,
        elapsed: f32,
        duration: f32,
        time: &Time,
    ) {
        let now = time.elapsed_secs_f64();
        if self
            .blend
            .as_ref()
            .is_some_and(|blend| blend.weight_at(now) > 0.5)
        {
            self.promote_blend();
        }
        let mut blend = VatBlend::new(clip, elapsed, 0., now);
        blend.fade(1., duration, now);
        self.blend = Some(blend);
        if duration <= 0. {
            self.promote_blend();
        }
    }

    /// Sets the blend layer's weight, stopping any running fade. Does nothing without a blend.
    pub fn set_blend_weight(&mut self, weight: f32, time: &Time) {
        if let Some(blend) = &mut self.blend {
            blend.fade(weight, 0., time.elapsed_secs_f64());
        }
    }

    /// Ramps the blend layer's weight to `target` over `duration` seconds. Reaching 1 promotes
    /// the blend layer to primary; reaching 0 clears it. Does nothing without a blend.
    pub fn fade_blend_weight(&mut self, target: f32, duration: f32, time: &Time) {
        if let Some(blend) = &mut self.blend {
            blend.fade(target, duration, time.elapsed_secs_f64());
        }
    }

    /// Removes the blend layer, leaving only the primary layer.
    pub fn clear_blend(&mut self) {
        self.blend = None;
    }

    /// The blend layer's clip, if there is a blend.
    pub fn blend_clip(&self) -> Option<&Handle<VatAnimationClip>> {
        self.blend.as_ref().map(|blend| &blend.layer.clip)
    }

    /// The blend layer's weight (0 when there is no blend).
    pub fn blend_weight(&self, time: &Time) -> f32 {
        self.blend
            .as_ref()
            .map_or(0., |blend| blend.weight_at(time.elapsed_secs_f64()))
    }

    /// The blend layer's playback position in seconds, if there is a blend.
    pub fn blend_elapsed(&self, time: &Time) -> Option<f32> {
        let now = time.elapsed_secs_f64();
        self.blend.as_ref().map(|blend| blend.layer.elapsed_at(now))
    }

    /// Jumps the blend layer to `seconds` into its clip. Does nothing without a blend.
    pub fn seek_blend(&mut self, seconds: f32, time: &Time) {
        if let Some(blend) = &mut self.blend {
            blend.layer.seek(seconds, time.elapsed_secs_f64());
        }
    }

    /// Pauses the blend layer at its current position. Does nothing without a blend.
    pub fn pause_blend(&mut self, time: &Time) {
        if let Some(blend) = &mut self.blend {
            blend.layer.set_playing(false, time.elapsed_secs_f64());
        }
    }

    /// Resumes the blend layer from its current position. Does nothing without a blend.
    pub fn resume_blend(&mut self, time: &Time) {
        if let Some(blend) = &mut self.blend {
            blend.layer.set_playing(true, time.elapsed_secs_f64());
        }
    }

    /// Changes the blend layer's speed without a jump. Does nothing without a blend.
    pub fn set_blend_speed(&mut self, speed: f32, time: &Time) {
        if let Some(blend) = &mut self.blend {
            blend.layer.set_speed(speed, time.elapsed_secs_f64());
        }
    }

    /// Elapsed app time in seconds at which a running weight fade reaches 1 or 0.
    pub fn blend_end_time(&self) -> Option<f64> {
        self.blend.as_ref().and_then(VatBlend::end_time)
    }

    /// Finishes a fade that is over at `now`: promotes the blend layer at weight 1, or clears it
    /// at weight 0. Returns whether anything changed.
    pub(crate) fn settle_blend(&mut self, now: f64) -> bool {
        let Some(blend) = &self.blend else {
            return false;
        };
        if blend.end_time().is_none_or(|end| end > now) {
            return false;
        }
        if blend.weight_at(now) >= 1. {
            self.promote_blend();
        } else {
            self.blend = None;
        }
        true
    }

    fn promote_blend(&mut self) {
        if let Some(blend) = self.blend.take() {
            self.primary = blend.layer;
            // A different clip from a new position: its finish must not count for the old run.
            self.run = next_run();
        }
    }

    /// Builds the GPU blend data for this animator, given the blend layer's clip. See
    /// [`instance_data`](Self::instance_data) for `wrap_base`. No blend, or blending disabled,
    /// gives weight 0.
    pub fn blend_data(&self, clip: Option<&VatAnimationClip>, wrap_base: f64) -> VatBlendData {
        let (Some(blend), Some(clip), true) = (&self.blend, clip, self.blending) else {
            return VatBlendData::default();
        };
        let mut weight_rate = blend.weight_rate;
        let mut weight_offset = blend.weight_anchor as f64
            + (wrap_base - blend.weight_anchor_time) * weight_rate as f64;
        // Once the fade is over for every shader time from here on, hold the end weight, which
        // also keeps the offset small however long ago the fade started.
        if (weight_offset >= 1. && weight_rate >= 0.)
            || (weight_offset <= 0. && weight_rate <= 0.)
        {
            weight_offset = weight_offset.clamp(0., 1.);
            weight_rate = 0.;
        }
        VatBlendData {
            layer: blend.layer.instance_data(clip, wrap_base),
            weight_rate,
            weight_offset: weight_offset as f32,
        }
    }
}

/// Data sent to the GPU for each instance, containing the current animation state.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Reflect, ShaderType, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VatInstanceData {
    /// The starting frame of the animation clip.
    pub start_frame: u32,
    /// The total number of frames in the clip.
    pub frame_count: u32,
    /// The playback rate in clip cycles per second (speed / duration).
    pub rate: f32,
    /// The clip progress at shader time zero, in clip cycles.
    pub offset: f32,
    /// Non-zero if the clip loops; otherwise playback holds the first or last frame.
    pub looping: u32,
}

impl Default for VatInstanceData {
    /// No clip: the shader shows `start_frame` (frame 0) without animating.
    fn default() -> Self {
        Self {
            start_frame: 0,
            frame_count: 0,
            rate: 0.0,
            offset: 0.0,
            looping: 1,
        }
    }
}

/// Per-instance blend layer sent to the GPU, in a buffer parallel to the [`VatInstanceData`] one.
/// Requires the `blending` feature.
///
/// The shader mixes in `layer` with weight `saturate(globals.time * weight_rate + weight_offset)`.
#[cfg(feature = "blending")]
#[repr(C)]
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Reflect, ShaderType, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct VatBlendData {
    /// The blend layer's playback, as for the primary layer.
    pub layer: VatInstanceData,
    /// Change of the weight per second of shader time.
    pub weight_rate: f32,
    /// The weight at shader time zero, before clamping to `0..=1`.
    pub weight_offset: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::time::Duration;

    fn clip(looping: bool) -> VatAnimationClip {
        // 20 frames at 10 fps = 2 seconds
        VatAnimationClip {
            start_frame: 5,
            end_frame: 25,
            frame_rate: 10.0,
            looping,
        }
    }

    fn time_at(seconds: f64) -> Time {
        let mut time = Time::<()>::default();
        time.advance_to(Duration::from_secs_f64(seconds));
        time
    }

    fn cycle(progress: f32) -> f32 {
        progress.rem_euclid(1.0)
    }

    /// What the shader computes before looping/clamping, in clip cycles.
    fn gpu_progress(animator: &VatAnimator, clip: &VatAnimationClip, time: &Time) -> f32 {
        let wrap_base = time.elapsed_secs_f64() - time.elapsed_secs_wrapped_f64();
        let data = animator.instance_data(clip, wrap_base);
        time.elapsed_secs_wrapped() * data.rate + data.offset
    }

    fn animator_at(seconds: f64) -> VatAnimator {
        let mut animator = VatAnimator::default();
        animator.primary.anchor_time = Some(seconds);
        animator
    }

    #[test]
    fn test_elapsed_advances_with_speed() {
        let mut animator = animator_at(10.0);
        assert_eq!(animator.elapsed(&time_at(11.5)), 1.5);

        animator.set_speed(2.0, &time_at(11.5));
        assert_eq!(
            animator.elapsed(&time_at(11.5)),
            1.5,
            "speed change must not jump"
        );
        assert_eq!(animator.elapsed(&time_at(12.0)), 2.5);
    }

    #[test]
    fn test_pause_holds_current_position() {
        let mut animator = animator_at(0.0);
        animator.pause(&time_at(3.0));
        assert_eq!(animator.elapsed(&time_at(10.0)), 3.0);

        animator.resume(&time_at(10.0));
        assert_eq!(animator.elapsed(&time_at(11.0)), 4.0);
    }

    #[test]
    fn test_seek_and_play() {
        let mut animator = animator_at(0.0).with_speed(0.5);
        animator.seek(1.25, &time_at(4.0));
        assert_eq!(animator.elapsed(&time_at(6.0)), 2.25);

        animator.pause(&time_at(6.0));
        animator.play(Handle::default(), &time_at(8.0));
        assert!(animator.is_playing());
        assert_eq!(
            animator.elapsed(&time_at(10.0)),
            1.0,
            "play restarts at the clip start"
        );
    }

    #[test]
    fn test_gpu_progress_matches_elapsed() {
        let clip = clip(true);
        let animator = animator_at(1.0).with_speed(1.5).with_elapsed(0.3);
        for seconds in [1.0, 2.7, 9.0] {
            let time = time_at(seconds);
            let expected = animator.elapsed(&time) / clip.duration().unwrap();
            assert!((cycle(gpu_progress(&animator, &clip, &time)) - cycle(expected)).abs() < 1e-4);

            let once = VatAnimationClip {
                looping: false,
                ..clip
            };
            assert!((gpu_progress(&animator, &once, &time) - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn test_gpu_progress_survives_time_wrap() {
        let clip = clip(true);
        let animator = animator_at(5.0);

        let mut before = time_at(0.0);
        before.set_wrap_period(Duration::from_secs(10));
        before.advance_to(Duration::from_secs_f64(9.5));
        let mut after = before;
        after.advance_to(Duration::from_secs_f64(10.5));

        // Shader time jumps from 9.5 to 0.5, but progress must still advance by 1 second.
        let delta =
            gpu_progress(&animator, &clip, &after) - gpu_progress(&animator, &clip, &before);
        assert!((cycle(delta) - 1.0 / clip.duration().unwrap()).abs() < 1e-4);
    }

    #[test]
    fn test_looping_offset_stays_small_after_long_uptime() {
        let clip = clip(true);
        let animator = animator_at(0.0);
        // A day in, with the default one-hour wrap period.
        let data = animator.instance_data(&clip, 24.0 * 3600.0);
        assert!(
            (0.0..1.0).contains(&data.offset),
            "offset {} lost f32 precision",
            data.offset
        );
    }

    #[test]
    fn test_reinserted_animator_is_anchored() {
        let mut world = World::new();
        world.insert_resource(time_at(3.0));
        let entity = world.spawn(VatAnimator::default()).id();
        assert_eq!(
            world
                .get::<VatAnimator>(entity)
                .unwrap()
                .primary
                .anchor_time,
            Some(3.)
        );

        world.insert_resource(time_at(7.0));
        world.entity_mut(entity).insert(VatAnimator::default());
        assert_eq!(
            world
                .get::<VatAnimator>(entity)
                .unwrap()
                .primary
                .anchor_time,
            Some(7.)
        );

        // A clone keeps its anchor.
        let copy = world.get::<VatAnimator>(entity).unwrap().clone();
        world.insert_resource(time_at(9.0));
        let child = world.spawn(copy).id();
        assert_eq!(
            world.get::<VatAnimator>(child).unwrap().primary.anchor_time,
            Some(7.)
        );
    }

    #[test]
    fn test_finish_time() {
        let animator = animator_at(10.0).with_elapsed(0.5);
        assert_eq!(animator.finish_time(&clip(false)), Some(11.5));
        assert_eq!(
            animator.finish_time(&clip(true)),
            None,
            "looping clips never finish"
        );
        assert_eq!(animator.clone().paused().finish_time(&clip(false)), None);

        let backwards = animator_at(10.0).with_elapsed(0.5).with_speed(-0.5);
        assert_eq!(backwards.finish_time(&clip(false)), Some(11.0));

        let past_end = animator_at(10.0).with_elapsed(5.0);
        assert_eq!(
            past_end.finish_time(&clip(false)),
            None,
            "already finished: no second event"
        );
    }

    #[test]
    fn test_instance_data_looping_flag() {
        let animator = animator_at(0.0);
        assert_eq!(animator.instance_data(&clip(true), 0.0).looping, 1);
        assert_eq!(animator.instance_data(&clip(false), 0.).looping, 0);
    }

    #[cfg(feature = "blending")]
    mod blending {
        use super::*;

        /// What the shader computes for the blend: (weight, blend layer progress in cycles).
        fn gpu_blend(animator: &VatAnimator, clip: &VatAnimationClip, time: &Time) -> (f32, f32) {
            let wrap_base = time.elapsed_secs_f64() - time.elapsed_secs_wrapped_f64();
            let data = animator.blend_data(Some(clip), wrap_base);
            let t = time.elapsed_secs_wrapped();
            (
                (t * data.weight_rate + data.weight_offset).clamp(0., 1.),
                t * data.layer.rate + data.layer.offset,
            )
        }

        fn blending_at(seconds: f64) -> VatAnimator {
            animator_at(seconds).with_blending()
        }

        #[test]
        fn test_gpu_weight_matches_cpu_weight() {
            let clip = clip(true);
            let mut animator = blending_at(0.);
            animator.crossfade_to(Handle::default(), 0., 2., &time_at(1.));
            for seconds in [0.5, 1., 1.5, 2.9, 3., 4.] {
                let time = time_at(seconds);
                let (weight, _) = gpu_blend(&animator, &clip, &time);
                assert!(
                    (weight - animator.blend_weight(&time)).abs() < 1e-5,
                    "at {seconds}: gpu {weight}, cpu {}",
                    animator.blend_weight(&time)
                );
            }
            assert_eq!(animator.blend_weight(&time_at(2.)), 0.5);
        }

        #[test]
        fn test_gpu_weight_survives_time_wrap() {
            let clip = clip(true);
            let mut animator = blending_at(0.);
            animator.crossfade_to(Handle::default(), 0., 4., &time_at(8.));

            let mut before = time_at(0.);
            before.set_wrap_period(core::time::Duration::from_secs(10));
            before.advance_to(core::time::Duration::from_secs_f64(9.5));
            let mut after = before;
            after.advance_to(core::time::Duration::from_secs_f64(10.5));

            assert!((gpu_blend(&animator, &clip, &before).0 - 0.375).abs() < 1e-5);
            assert!((gpu_blend(&animator, &clip, &after).0 - 0.625).abs() < 1e-5);
        }

        #[test]
        fn test_blend_layer_progress_matches_its_elapsed() {
            let clip = clip(false);
            let mut animator = blending_at(0.);
            animator.set_blend(Handle::default(), 0.25, 0.5, &time_at(1.));
            animator.set_blend_speed(0.5, &time_at(1.));
            for seconds in [1., 2., 3.5] {
                let time = time_at(seconds);
                let expected = animator.blend_elapsed(&time).unwrap() / clip.duration().unwrap();
                let (_, progress) = gpu_blend(&animator, &clip, &time);
                assert!((progress - expected).abs() < 1e-4);
            }
            // The primary layer is untouched by the blend layer's speed.
            assert_eq!(animator.elapsed(&time_at(3.)), 3.);
        }

        #[test]
        fn test_no_blend_data_without_blending() {
            let clip = clip(true);
            let mut animator = animator_at(0.);
            animator.set_blend(Handle::default(), 0., 1., &time_at(0.));
            assert_eq!(
                animator.blend_data(Some(&clip), 0.),
                VatBlendData::default()
            );
            animator.set_blending(true);
            assert_ne!(
                animator.blend_data(Some(&clip), 0.),
                VatBlendData::default()
            );
            assert_eq!(animator.blend_data(None, 0.), VatBlendData::default());
        }

        #[test]
        fn test_finished_fade_holds_its_weight_on_gpu() {
            let clip = clip(true);
            let mut animator = blending_at(0.);
            animator.crossfade_to(Handle::default(), 0., 1., &time_at(0.));
            // A day later, unsettled: weight 1, with no rate left to lose precision to.
            let data = animator.blend_data(Some(&clip), 24. * 3600.);
            assert_eq!((data.weight_rate, data.weight_offset), (0., 1.));
        }

        #[test]
        fn test_crossfade_settles_into_primary() {
            let walk =
                Handle::<VatAnimationClip>::Uuid(bevy::asset::uuid::Uuid::from_u128(1), default());
            let mut animator = blending_at(0.);
            animator.crossfade_to(walk.clone(), 0.5, 2., &time_at(1.));
            assert_eq!(animator.blend_end_time(), Some(3.));
            assert!(!animator.settle_blend(2.9), "fade still running");

            assert!(animator.settle_blend(3.));
            assert_eq!(animator.current_clip(), &walk);
            assert!(animator.blend_clip().is_none());
            // The promoted layer keeps playing from where the blend layer was.
            assert_eq!(animator.elapsed(&time_at(4.)), 3.5);
        }

        #[test]
        fn test_fade_out_clears_blend() {
            let mut animator = blending_at(0.);
            animator.set_blend(Handle::default(), 0., 0.5, &time_at(0.));
            animator.fade_blend_weight(0., 1., &time_at(1.));
            assert_eq!(animator.blend_end_time(), Some(2.));
            assert!(animator.settle_blend(2.));
            assert!(animator.blend_clip().is_none());
            assert_eq!(animator.current_clip(), &Handle::default());
        }

        #[test]
        fn test_static_blend_never_settles() {
            let mut animator = blending_at(0.);
            animator.set_blend(Handle::default(), 0., 1., &time_at(0.));
            assert_eq!(animator.blend_end_time(), None);
            assert!(!animator.settle_blend(100.));
            assert!(animator.blend_clip().is_some());
        }

        #[test]
        fn test_crossfade_mid_fade_keeps_dominant_layer() {
            let a =
                Handle::<VatAnimationClip>::Uuid(bevy::asset::uuid::Uuid::from_u128(1), default());
            let b =
                Handle::<VatAnimationClip>::Uuid(bevy::asset::uuid::Uuid::from_u128(2), default());
            let c =
                Handle::<VatAnimationClip>::Uuid(bevy::asset::uuid::Uuid::from_u128(3), default());

            let mut animator = blending_at(0.);
            animator.play(a.clone(), &time_at(0.));
            animator.crossfade_to(b.clone(), 0., 1., &time_at(0.));
            // 25% into the fade: `a` still dominates and stays primary.
            animator.crossfade_to(c.clone(), 0., 1., &time_at(0.25));
            assert_eq!(
                (animator.current_clip(), animator.blend_clip()),
                (&a, Some(&c))
            );

            // 75% into the next fade: `c` dominates and becomes primary.
            animator.crossfade_to(b.clone(), 0., 1., &time_at(1.));
            assert_eq!(
                (animator.current_clip(), animator.blend_clip()),
                (&c, Some(&b))
            );
            assert_eq!(animator.blend_weight(&time_at(1.)), 0.);
        }

        #[test]
        fn test_zero_duration_crossfade_switches_at_once() {
            let b =
                Handle::<VatAnimationClip>::Uuid(bevy::asset::uuid::Uuid::from_u128(2), default());
            let mut animator = blending_at(0.);
            animator.crossfade_to(b.clone(), 1., 0., &time_at(2.));
            assert_eq!(animator.current_clip(), &b);
            assert!(animator.blend_clip().is_none());
            assert_eq!(animator.elapsed(&time_at(2.)), 1.);
        }

        #[test]
        fn test_promoting_blend_starts_new_run() {
            let mut animator = blending_at(0.);
            let run = animator.run;
            animator.crossfade_to(Handle::default(), 0., 0., &time_at(1.));
            assert_ne!(animator.run, run);
        }
    }
}
