//! Blending between VAT animations. Run with `--features blending`.
//!
//! * Left fox: crossfades to the next clip on Space.
//! * Middle fox: blends two poses of the same clip, half a cycle apart; Up/Down change the weight.
//! * Right fox: plays without blending, for comparison. B toggles blending on it.

use bevy::prelude::*;
use bevy_open_vat::prelude::*;

const CROSSFADE_SECONDS: f32 = 0.4;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, OpenVatPlugin))
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (crossfade, adjust_weight, toggle_blending, update_text),
        )
        .run();
}

#[derive(Resource)]
struct Clips(Vec<Handle<VatAnimationClip>>);

#[derive(Component)]
struct Crossfader {
    next: usize,
}

#[derive(Component)]
struct FrameBlender;

#[derive(Component)]
struct Plain;

#[derive(Component)]
struct Help;

fn setup(mut commands: Commands, asset_server: Res<AssetServer>) {
    let remap_info: Handle<RemapInfo> = asset_server.load("models/vat/Fox-remap_info.json");
    let vat_texture = asset_server.load("models/vat/Fox_vat.exr");
    let clips: Vec<Handle<VatAnimationClip>> = ["Walk", "Run", "Survey"]
        .into_iter()
        .map(|name| asset_server.load(format!("models/vat/Fox-remap_info.json#{name}")))
        .collect();
    let fox = asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/vat/Fox.glb"));
    let animator = || VatAnimator::new(remap_info.clone(), vat_texture.clone(), clips[0].clone());
    let at = |x: f32| {
        Transform::from_xyz(x, 0., 0.)
            .with_scale(Vec3::splat(0.02))
            .with_rotation(Quat::from_rotation_y(0.5))
    };

    commands.spawn((
        WorldAssetRoot(fox.clone()),
        at(-3.),
        animator().with_blending(),
        Crossfader { next: 1 },
    ));

    let mut blender = animator().with_blending();

    // The same clip blended over itself: Walk is 17 frames at 30 fps, so a half-cycle is ~0.28 s.
    blender.set_blend(clips[0].clone(), 17. / 30. / 2., 0.5, &Time::default());

    commands.spawn((WorldAssetRoot(fox.clone()), at(0.), blender, FrameBlender));

    commands.spawn((WorldAssetRoot(fox), at(3.), animator(), Plain));

    commands.insert_resource(Clips(clips));
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0., 2.5, 8.).looking_at(Vec3::new(0., 1., 0.), Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(4., 8., 4.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Text::default(),
        Help,
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(12.),
            left: Val::Px(12.),
            ..default()
        },
    ));
}

fn crossfade(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    clips: Res<Clips>,
    mut foxes: Query<(&mut VatAnimator, &mut Crossfader)>,
) {
    if !keys.just_pressed(KeyCode::Space) {
        return;
    }
    for (mut animator, mut fader) in &mut foxes {
        let clip = clips.0[fader.next].clone();
        animator.crossfade_to(clip, 0.0, CROSSFADE_SECONDS, &time);
        fader.next = (fader.next + 1) % clips.0.len();
    }
}

fn adjust_weight(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut foxes: Query<&mut VatAnimator, With<FrameBlender>>,
) {
    let delta = match (
        keys.pressed(KeyCode::ArrowUp),
        keys.pressed(KeyCode::ArrowDown),
    ) {
        (true, false) => 0.5,
        (false, true) => -0.5,
        _ => return,
    };
    for mut animator in &mut foxes {
        // `set_blend_weight` clamps to 0..=1, so it's fine to go .
        let weight = animator.blend_weight(&time) + delta * time.delta_secs();
        animator.set_blend_weight(weight, &time);
    }
}

fn toggle_blending(
    keys: Res<ButtonInput<KeyCode>>,
    mut foxes: Query<&mut VatAnimator, With<Plain>>,
) {
    if keys.just_pressed(KeyCode::KeyB) {
        for mut animator in &mut foxes {
            let enabled = animator.blending();
            animator.set_blending(!enabled);
        }
    }
}

fn update_text(
    time: Res<Time>,
    crossfaders: Query<&VatAnimator, With<Crossfader>>,
    blenders: Query<&VatAnimator, With<FrameBlender>>,
    plain: Query<&VatAnimator, With<Plain>>,
    mut text: Single<&mut Text, With<Help>>,
) {
    let fade = crossfaders
        .iter()
        .next()
        .map_or(0.0, |animator| animator.blend_weight(&time));
    let frame = blenders
        .iter()
        .next()
        .map_or(0.0, |animator| animator.blend_weight(&time));
    let plain = plain.iter().next().is_some_and(VatAnimator::blending);
    text.0 = format!(
        "Space: crossfade the left fox to the next clip (fade weight {fade:.2})\n\
         Up/Down: middle fox's weight between two poses of Walk ({frame:.2})\n\
         B: toggle the blend shader on the right fox (on: {plain})"
    );
}
