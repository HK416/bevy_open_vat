//! A crowd of foxes, each crossfading to another clip at its own random times, so only part of the
//! crowd is fading at any moment. Run with `--features blending`, and `-- --count 5000` for
//! another crowd size.

use std::time::Duration;

use argh::FromArgs;
use bevy::prelude::*;
use bevy_open_vat::prelude::*;

#[derive(FromArgs, Resource)]
/// `blend_crowd`: foxes crossfading between clips at random times
struct Args {
    /// total number of foxes.
    #[argh(option, default = "1000")]
    count: usize,
}

const CROSSFADE: Duration = Duration::from_millis(500);
const SPACING: f32 = 1.5;

fn main() {
    // `from_env` panics on the web
    #[cfg(not(target_arch = "wasm32"))]
    let args: Args = argh::from_env();
    #[cfg(target_arch = "wasm32")]
    let args = Args::from_args(&[], &[]).unwrap();

    App::new()
        .add_plugins((DefaultPlugins, OpenVatPlugin))
        .insert_resource(args)
        .add_systems(Startup, setup)
        .add_systems(Update, (switch_clips, update_text))
        .run();
}

#[derive(Resource)]
struct Clips(Vec<Handle<VatAnimationClip>>);

/// When a fox switches clips next, in seconds of app time, and its own random sequence.
#[derive(Component)]
struct NextSwitch {
    at: f32,
    seed: u32,
}

impl NextSwitch {
    /// A xorshift step: enough randomness for a crowd, without a dependency.
    fn random(&mut self) -> u32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed
    }

    /// Two to six seconds from `now`.
    fn schedule(&mut self, now: f32) {
        self.at = now + 2.0 + (self.random() % 4000) as f32 / 1000.0;
    }
}

#[derive(Component)]
struct Help;

fn setup(mut commands: Commands, asset_server: Res<AssetServer>, args: Res<Args>) {
    let remap_info: Handle<RemapInfo> = asset_server.load("models/vat/Fox-remap_info.json");
    let vat_texture = asset_server.load("models/vat/Fox_vat.exr");
    let clips: Vec<Handle<VatAnimationClip>> = ["Walk", "Run", "Survey"]
        .into_iter()
        .map(|name| asset_server.load(format!("models/vat/Fox-remap_info.json#{name}")))
        .collect();
    let fox = asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/vat/Fox.glb"));

    // A square grid centred on the origin.
    let side = (args.count as f32).sqrt().ceil() as usize;
    let offset = (side as f32 - 1.0) * SPACING / 2.0;
    for i in 0..args.count {
        let mut next = NextSwitch {
            at: 0.0,
            // Odd, so never the zero state xorshift cannot leave.
            seed: (i as u32).wrapping_mul(2_654_435_761) | 1,
        };
        next.schedule(0.0);
        let (x, z) = ((i % side) as f32, (i / side) as f32);
        let animator = VatAnimator::new(
            remap_info.clone(),
            vat_texture.clone(),
            clips[i % clips.len()].clone(),
        )
        .with_elapsed((next.random() % 1000) as f32 / 1000.0);
        commands.spawn((
            WorldAssetRoot(fox.clone()),
            Transform::from_xyz(x * SPACING - offset, 0., z * SPACING - offset)
                .with_scale(Vec3::splat(0.01)),
            animator,
            VatTransitions::new(),
            next,
        ));
    }
    commands.insert_resource(Clips(clips));

    let extent = offset.max(SPACING);
    commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(0., extent * 1.2, extent * 2.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight::default(),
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

/// Crossfades each fox whose time has come to one of the other clips.
fn switch_clips(
    time: Res<Time>,
    clips: Res<Clips>,
    mut foxes: Query<(&mut VatAnimator, &mut VatTransitions, &mut NextSwitch)>,
) {
    let now = time.elapsed_secs();
    for (mut animator, mut transitions, mut next) in &mut foxes {
        if now < next.at {
            continue;
        }
        let current = clips
            .0
            .iter()
            .position(|clip| clip == animator.current_clip())
            .unwrap_or(0);
        let other = (current + 1 + next.random() as usize % (clips.0.len() - 1)) % clips.0.len();
        transitions.play(&mut animator, clips.0[other].clone(), CROSSFADE, &time);
        next.schedule(now);
    }
}

fn update_text(transitions: Query<&VatTransitions>, mut text: Single<&mut Text, With<Help>>) {
    let fading = transitions.iter().filter(|t| t.is_fading()).count();
    text.0 = format!("Fading: {fading} of {} foxes", transitions.iter().len());
}
