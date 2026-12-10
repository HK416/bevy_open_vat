//! Two clips mixed at a held weight. Run with `--features blending`.
//!
//! The fox walks with `Run` blended over it:
//! * Up / Down: change the weight of `Run` by 0.1, over a short ramp.
//! * Left / Right: slow down or speed up `Run` alone.
//! * Backspace: fade `Run` out and end the blend; Up blends it in again.

use std::time::Duration;

use bevy::prelude::*;
use bevy_open_vat::prelude::*;

const RAMP: Duration = Duration::from_millis(200);

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, OpenVatPlugin))
        .add_systems(Startup, setup)
        .add_systems(Update, (control, update_text))
        .run();
}

/// The blended clip.
#[derive(Resource)]
struct Run(Handle<VatAnimationClip>);

#[derive(Component)]
struct Help;

fn setup(mut commands: Commands, asset_server: Res<AssetServer>, time: Res<Time>) {
    let remap_info: Handle<RemapInfo> = asset_server.load("models/vat/Fox-remap_info.json");
    let vat_texture = asset_server.load("models/vat/Fox_vat.exr");
    let walk = asset_server.load("models/vat/Fox-remap_info.json#Walk");
    let run = asset_server.load("models/vat/Fox-remap_info.json#Run");
    let fox = asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/vat/Fox.glb"));

    let animator = VatAnimator::new(remap_info, vat_texture, walk);
    let mut transitions = VatTransitions::new();
    // Shows once both clips have loaded.
    transitions.blend(&animator, run.clone(), 0.3, Duration::ZERO, &time);
    commands.spawn((
        WorldAssetRoot(fox),
        Transform::from_scale(Vec3::splat(0.02)).with_rotation(Quat::from_rotation_y(0.5)),
        animator,
        transitions,
    ));
    commands.insert_resource(Run(run));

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

fn control(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    run: Res<Run>,
    fox: Single<(&VatAnimator, &mut VatTransitions)>,
) {
    let (animator, mut transitions) = fox.into_inner();
    if keys.just_pressed(KeyCode::Backspace) {
        transitions.stop_blend(RAMP, &time);
    }
    // The weight asked for so far: 0 without a blend, or for one being stopped.
    let target = transitions.blend_target().unwrap_or(0.0);
    let step = match (
        keys.just_pressed(KeyCode::ArrowUp),
        keys.just_pressed(KeyCode::ArrowDown),
    ) {
        (true, false) => 0.1,
        // Lowers the blend in place; with none, or one being stopped, there is nothing to lower.
        (false, true) if target > 0.0 => -0.1,
        _ => 0.0,
    };
    if step != 0.0 {
        // In whole tenths, so that 0 is exact.
        let weight = ((target + step) * 10.0).round().clamp(0.0, 10.0) / 10.0;
        // Moves the weight of the blend in place, or starts a new one.
        transitions.blend(animator, run.0.clone(), weight, RAMP, &time);
    }
    let speed = transitions.blend_speed().unwrap_or(1.0);
    let speed = match (
        keys.just_pressed(KeyCode::ArrowLeft),
        keys.just_pressed(KeyCode::ArrowRight),
    ) {
        (true, false) => speed - 0.25,
        (false, true) => speed + 0.25,
        _ => return,
    };
    if let Some(mut layer) = transitions.blend_layer_mut() {
        layer.set_speed(speed, &time);
    }
}

fn update_text(
    time: Res<Time>,
    fox: Single<&VatTransitions>,
    mut text: Single<&mut Text, With<Help>>,
) {
    let transitions = *fox;
    let state = match transitions.blend_speed() {
        Some(speed) => format!(
            "Run over Walk: weight {:.2}, speed {speed:.2}",
            transitions.blend_weight(&time)
        ),
        None => "Walk alone".to_string(),
    };
    text.0 = format!(
        "Up / Down: weight of Run\n\
         Left / Right: speed of Run alone\n\
         Backspace: stop the blend\n\
         {state}"
    );
}
