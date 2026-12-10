//! Crossfading between VAT animations. Run with `--features blending`.
//!
//! Space switches both foxes to the next clip:
//! * Left fox: crossfades with `VatTransitions`.
//! * Right fox: switches instantly with `VatAnimator::play`, for comparison.

use std::time::Duration;

use bevy::prelude::*;
use bevy_open_vat::prelude::*;

const CROSSFADE: Duration = Duration::from_millis(400);

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, OpenVatPlugin))
        .add_systems(Startup, setup)
        .add_systems(Update, (switch_clips, update_text))
        .run();
}

#[derive(Resource)]
struct Clips {
    clips: Vec<Handle<VatAnimationClip>>,
    next: usize,
}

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
        at(-1.5),
        animator(),
        VatTransitions::new(),
    ));
    commands.spawn((WorldAssetRoot(fox), at(1.5), animator()));

    commands.insert_resource(Clips { clips, next: 1 });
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

fn switch_clips(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut clips: ResMut<Clips>,
    mut foxes: Query<(&mut VatAnimator, Option<&mut VatTransitions>)>,
) {
    if !keys.just_pressed(KeyCode::Space) {
        return;
    }
    let clip = clips.clips[clips.next].clone();
    clips.next = (clips.next + 1) % clips.clips.len();
    for (mut animator, transitions) in &mut foxes {
        match transitions {
            Some(mut transitions) => {
                transitions.play(&mut animator, clip.clone(), CROSSFADE, &time);
            }
            None => animator.play(clip.clone(), &time),
        }
    }
}

fn update_text(
    time: Res<Time>,
    transitions: Query<&VatTransitions>,
    mut text: Single<&mut Text, With<Help>>,
) {
    let weight = transitions
        .iter()
        .next()
        .map_or(0.0, |transitions| transitions.outgoing_weight(&time));
    text.0 = format!(
        "Space: switch both foxes to the next clip\n\
         Left: crossfades over {:.1} s (outgoing weight {weight:.2})\n\
         Right: switches instantly",
        CROSSFADE.as_secs_f32()
    );
}
