//! A one-shot clip over a looping one, with crossfades. Run with `--features blending`.
//!
//! The fox loops `Walk`. Space fades into `Survey`, played once; when it finishes, an observer on
//! `VatClipFinished` fades back to `Walk`. Pressing Space again restarts the one-shot with a fade.

use std::time::Duration;

use bevy::prelude::*;
use bevy_open_vat::prelude::*;

const FADE: Duration = Duration::from_millis(300);

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, OpenVatPlugin))
        .add_systems(Startup, setup)
        .add_systems(Update, (make_one_shot, play_one_shot, update_text))
        .add_observer(fade_back_to_walk)
        .run();
}

#[derive(Resource)]
struct Clips {
    walk: Handle<VatAnimationClip>,
    survey: Handle<VatAnimationClip>,
    /// `survey` played once, made by `make_one_shot`.
    one_shot: Option<Handle<VatAnimationClip>>,
}

#[derive(Component)]
struct Help;

fn setup(mut commands: Commands, asset_server: Res<AssetServer>) {
    let remap_info: Handle<RemapInfo> = asset_server.load("models/vat/Fox-remap_info.json");
    let vat_texture = asset_server.load("models/vat/Fox_vat.exr");
    let walk = asset_server.load("models/vat/Fox-remap_info.json#Walk");
    let survey = asset_server.load("models/vat/Fox-remap_info.json#Survey");
    let fox = asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/vat/Fox.glb"));

    commands.spawn((
        WorldAssetRoot(fox),
        Transform::from_scale(Vec3::splat(0.02)).with_rotation(Quat::from_rotation_y(0.5)),
        VatAnimator::new(remap_info, vat_texture, walk.clone()),
        VatTransitions::new(),
    ));
    commands.insert_resource(Clips {
        walk,
        survey,
        one_shot: None,
    });

    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0., 2., 6.).looking_at(Vec3::new(0., 1., 0.), Vec3::Y),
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

/// The fox's clips all loop, so the one-shot is a non-looping copy of `Survey`, made once that
/// clip has loaded.
fn make_one_shot(mut clips: ResMut<Clips>, mut assets: ResMut<Assets<VatAnimationClip>>) {
    if clips.one_shot.is_none()
        && let Some(&survey) = assets.get(&clips.survey)
    {
        let once = VatAnimationClip {
            looping: false,
            ..survey
        };
        clips.one_shot = Some(assets.add(once));
    }
}

/// Space fades into the one-shot, from its start even while it plays or fades back.
fn play_one_shot(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    clips: Res<Clips>,
    fox: Single<(&mut VatAnimator, &mut VatTransitions)>,
) {
    if let (true, Some(one_shot)) = (keys.just_pressed(KeyCode::Space), &clips.one_shot) {
        let (mut animator, mut transitions) = fox.into_inner();
        transitions.play(&mut animator, one_shot.clone(), FADE, &time);
    }
}

/// Only clips that do not loop finish, so this runs at the end of the one-shot alone.
fn fade_back_to_walk(
    finished: On<VatClipFinished>,
    time: Res<Time>,
    clips: Res<Clips>,
    mut foxes: Query<(&mut VatAnimator, &mut VatTransitions)>,
) {
    if let Ok((mut animator, mut transitions)) = foxes.get_mut(finished.entity) {
        transitions.play(&mut animator, clips.walk.clone(), FADE, &time);
    }
}

fn update_text(
    time: Res<Time>,
    clips: Res<Clips>,
    fox: Single<(&VatAnimator, &VatTransitions)>,
    mut text: Single<&mut Text, With<Help>>,
) {
    let (animator, transitions) = *fox;
    let clip = if Some(animator.current_clip()) == clips.one_shot.as_ref() {
        "Survey (once)"
    } else {
        "Walk"
    };
    text.0 = format!(
        "Space: play Survey once, then fade back to Walk\n\
         Clip: {clip}\n\
         Outgoing weight: {:.2}",
        transitions.outgoing_weight(&time)
    );
}
