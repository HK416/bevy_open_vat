//! Headless render tests.
//!
//! Each test renders to offscreen images with a fixed time step, captures frames with Bevy's
//! `Screenshot`, writes them to `target/render_tests/*.png` for inspection, and compares them
//! numerically. No reference images are stored: the control is always rendered in the same run.
//!
//! * `vat_matches_standard_material_at_zero_deformation`: the same mesh drawn with a plain
//!   `StandardMaterial` (control) and with a VAT texture that encodes zero offsets and the mesh's
//!   own normals (VAT), by two cameras in the same frame. The two images must match, which pins
//!   everything the VAT vertex shader has to forward unchanged: instance index (mesh flags,
//!   shadows), tangents (normal maps), vertex colors and motion vectors (TAA).
//! * `fox_animates_on_gpu_and_pauses`: real OpenVAT assets; frames differ while playing and are
//!   identical while paused.
//! * With the `blending` feature, crossfades on a cube whose VAT frames each shift it along X by a
//!   known amount: a paused mid-fade pose against a plain cube placed at the expected mix, a
//!   frozen pose against the live fade it was frozen from, and a finished fade against a mesh
//!   that never faded; and a held blend against a plain cube at the expected mix, over frames.
//!
//! A GPU adapter is required (Metal on macOS, Vulkan/lavapipe on Linux).

use std::{
    path::PathBuf,
    sync::{Mutex, Once},
    time::Duration,
};

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::{PluginGroupBuilder, PluginsState},
    camera::{RenderTarget, visibility::RenderLayers},
    core_pipeline::prepass::NormalPrepass,
    log::{
        LogPlugin,
        tracing::{Event, Level, Subscriber, field::Visit},
        tracing_subscriber::{Layer, layer::Context},
    },
    mesh::VertexAttributeValues,
    prelude::*,
    render::{
        RenderPlugin,
        render_resource::{Extent3d, TextureDimension, TextureFormat},
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
    winit::WinitPlugin,
};

use crate::{material::VatStandardMaterial, plugin::OpenVatPlugin, prelude::*};

const SIZE: u32 = 256;
const FRAME: Duration = Duration::from_micros(16_667);
/// Frames rendered before a capture is taken, so TAA history has converged.
const SETTLE_FRAMES: usize = 12;

// ---------- error capture ----------

static ERRORS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// Tests share the global logger and `ERRORS`, so they run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());
static LOGGER: Once = Once::new();

struct ErrorCapture;

impl<S: Subscriber> Layer<S> for ErrorCapture {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        if *event.metadata().level() != Level::ERROR {
            return;
        }
        struct Message(String);
        impl Visit for Message {
            fn record_debug(
                &mut self,
                _: &bevy::log::tracing::field::Field,
                v: &dyn std::fmt::Debug,
            ) {
                self.0.push_str(&format!("{v:?} "));
            }
        }
        let mut message = Message(String::new());
        event.record(&mut message);
        ERRORS.lock().unwrap().push(message.0);
    }
}

fn assert_no_errors() {
    let errors = ERRORS.lock().unwrap().clone();
    assert!(
        errors.is_empty(),
        "errors logged while rendering: {errors:#?}"
    );
}

// ---------- app / scene helpers ----------

#[derive(Resource, Default)]
struct Captures(Vec<Image>);

/// Returns `None` (and prints a note) when no GPU adapter is available, so the tests skip
/// instead of failing on a headless machine. Any other setup panic still propagates.
fn try_headless_app() -> Option<App> {
    try_headless_app_with(|plugins| plugins)
}

/// `try_headless_app` with `DefaultPlugins` changed by `customize`.
fn try_headless_app_with(customize: fn(PluginGroupBuilder) -> PluginGroupBuilder) -> Option<App> {
    match std::panic::catch_unwind(|| headless_app(customize)) {
        Ok(app) => Some(app),
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("");
            if message.contains("Unable to find a GPU") {
                eprintln!("skipping render test: no GPU adapter");
                None
            } else {
                std::panic::resume_unwind(payload)
            }
        }
    }
}

fn headless_app(customize: fn(PluginGroupBuilder) -> PluginGroupBuilder) -> App {
    ERRORS.lock().unwrap().clear();
    let mut app = App::new();
    let mut plugins = DefaultPlugins
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .set(RenderPlugin {
            synchronous_pipeline_compilation: true,
            ..default()
        })
        .disable::<WinitPlugin>();
    plugins = customize(plugins);
    // The global tracing subscriber can only be installed once per process; later apps reuse it.
    let mut first = false;
    LOGGER.call_once(|| first = true);
    plugins = if first {
        plugins.set(LogPlugin {
            custom_layer: |_| Some(Box::new(ErrorCapture)),
            ..default()
        })
    } else {
        plugins.disable::<LogPlugin>()
    };
    app.add_plugins((plugins, OpenVatPlugin))
        .insert_resource(TimeUpdateStrategy::ManualDuration(FRAME))
        .init_resource::<Captures>();
    // `App::run` would do this; the renderer is created asynchronously in `finish`.
    while app.plugins_state() != PluginsState::Ready {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app
}

/// Camera rendering into an offscreen image, optionally with TAA (depth + motion vector prepass)
/// and a normal prepass. Returns the render target.
fn spawn_camera(
    world: &mut World,
    eye: Vec3,
    look_at: Vec3,
    taa: bool,
    layers: RenderLayers,
) -> Handle<Image> {
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            SIZE,
            SIZE,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let mut camera = world.spawn((
        Camera3d::default(),
        RenderTarget::Image(target.clone().into()),
        Msaa::Off,
        Transform::from_translation(eye).looking_at(look_at, Vec3::Y),
        layers,
    ));
    if taa {
        camera.insert((TemporalAntiAliasing::default(), NormalPrepass));
    }
    target
}

fn spawn_light(world: &mut World, layers: RenderLayers) {
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 10_000.0,
            ..default()
        },
        Transform::from_xyz(3.0, 8.0, 2.0).looking_at(Vec3::ZERO, Vec3::Y),
        layers,
    ));
}

fn run_frames(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

/// Runs `app.update()` until `done` returns true, failing after `max_frames`.
fn run_until(app: &mut App, max_frames: usize, mut done: impl FnMut(&mut World) -> bool) {
    for _ in 0..max_frames {
        app.update();
        if done(app.world_mut()) {
            return;
        }
    }
    panic!("condition not met within {max_frames} frames");
}

fn output_path(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/render_tests");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(format!("{name}.png"))
}

/// Captures every target in the same frame, saves each as `target/render_tests/<name>.png`, and
/// returns the images in the given order.
fn capture_all(app: &mut App, targets: &[(&Handle<Image>, &str)]) -> Vec<Image> {
    let before = app.world().resource::<Captures>().0.len();
    for (target, name) in targets {
        app.world_mut()
            .spawn(Screenshot::image((*target).clone()))
            .observe(save_to_disk(output_path(name)))
            .observe(
                |shot: On<ScreenshotCaptured>, mut captures: ResMut<Captures>| {
                    captures.0.push(shot.image.clone());
                },
            );
    }
    run_until(app, 20, |world| {
        world.resource::<Captures>().0.len() >= before + targets.len()
    });
    app.world().resource::<Captures>().0[before..].to_vec()
}

fn capture(app: &mut App, target: &Handle<Image>, name: &str) -> Image {
    capture_all(app, &[(target, name)]).remove(0)
}

// ---------- image comparison ----------

struct Diff {
    /// Mean absolute RGB difference on a 0..255 scale.
    mean: f64,
    /// Fraction of pixels whose largest channel difference exceeds 32.
    bad_fraction: f64,
}

fn diff(a: &Image, b: &Image) -> Diff {
    let (a, b) = (a.data.as_ref().unwrap(), b.data.as_ref().unwrap());
    assert_eq!(a.len(), b.len(), "captures differ in size");
    let (mut sum, mut bad) = (0u64, 0usize);
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let channel = |i: usize| (pa[i] as i32 - pb[i] as i32).unsigned_abs();
        let d = [channel(0), channel(1), channel(2)];
        sum += d.iter().map(|&c| c as u64).sum::<u64>();
        if d.iter().any(|&c| c > 32) {
            bad += 1;
        }
    }
    let pixels = a.len() / 4;
    Diff {
        mean: sum as f64 / (pixels as f64 * 3.0),
        bad_fraction: bad as f64 / pixels as f64,
    }
}

/// Number of pixels that differ from the clear color.
fn drawn_pixels(image: &Image, clear: [u8; 3]) -> usize {
    image
        .data
        .as_ref()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[..3] != clear)
        .count()
}

// ---------- zero-deformation VAT assets ----------

/// A VAT texture that leaves `mesh` exactly where it is: every position texel decodes to a zero
/// offset (with a `[-1, 1]` remap) and every normal texel is the mesh's own normal, stored in
/// Blender's Z-up space as OpenVAT does. Layout: one column per vertex, `frames` rows of
/// positions followed by `frames` rows of normals.
fn identity_vat_texture(mesh: &Mesh, frames: u32) -> Image {
    vat_texture(mesh, &vec![0.0; frames as usize])
}

/// Like `identity_vat_texture`, but frame `n` shifts the whole mesh by `x_offsets[n]` along X.
fn vat_texture(mesh: &Mesh, x_offsets: &[f32]) -> Image {
    let Some(VertexAttributeValues::Float32x3(normals)) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
    else {
        panic!("mesh has no normals");
    };
    let width = normals.len() as u32;
    let frames = x_offsets.len() as u32;
    let mut data = Vec::with_capacity((width * frames * 2 * 16) as usize);
    for x in x_offsets {
        for _ in 0..width {
            let x = x * 0.5 + 0.5;
            data.extend([x, 0.5, 0.5, 1.0].iter().flat_map(|f| f.to_le_bytes()));
        }
    }
    for _ in 0..frames {
        for [x, y, z] in normals {
            // Bevy (x, y, z) -> Blender (x, -z, y), then [-1, 1] -> [0, 1].
            let n = Vec3::new(*x, -*z, *y) * 0.5 + 0.5;
            data.extend([n.x, n.y, n.z, 1.0].iter().flat_map(|f| f.to_le_bytes()));
        }
    }
    Image::new(
        Extent3d {
            width,
            height: frames * 2,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba32Float,
        default(),
    )
}

/// UV1 pointing each vertex at its own column in frame 0.
fn vat_uvs(vertex_count: usize, texture_height: u32) -> VertexAttributeValues {
    let v = 0.5 / texture_height as f32;
    VertexAttributeValues::Float32x2(
        (0..vertex_count)
            .map(|i| [(i as f32 + 0.5) / vertex_count as f32, v])
            .collect(),
    )
}

/// A cuboid with tangents, per-vertex colors and VAT UVs, so the `VERTEX_TANGENTS` and
/// `VERTEX_COLORS` shader paths are exercised.
fn test_mesh(texture_height: u32) -> Mesh {
    let mut mesh = Cuboid::default().mesh().build();
    let count = mesh.count_vertices();
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, vat_uvs(count, texture_height));
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        VertexAttributeValues::Float32x4(
            (0..count)
                .map(|i| {
                    [
                        (i % 3) as f32 / 2.0,
                        (i % 5) as f32 / 4.0,
                        (i % 7) as f32 / 6.0,
                        1.0,
                    ]
                })
                .collect(),
        ),
    );
    mesh.generate_tangents().unwrap();
    mesh
}

/// 8×8 linear normal map alternating flat and tilted normals, so tangent handling shows.
fn normal_map() -> Image {
    let mut data = Vec::with_capacity(8 * 8 * 4);
    for y in 0..8 {
        for x in 0..8 {
            let n = if (x + y) % 2 == 0 {
                Vec3::new(0.6, 0.0, 0.8)
            } else {
                Vec3::Z
            };
            let n = (n * 0.5 + 0.5) * 255.0;
            data.extend([n.x as u8, n.y as u8, n.z as u8, 255]);
        }
    }
    Image::new(
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        default(),
    )
}

#[derive(Component)]
struct Spinning;

fn spin(mut query: Query<&mut Transform, With<Spinning>>) {
    for mut transform in &mut query {
        transform.rotate_y(0.02);
    }
}

// ---------- tests ----------

#[test]
fn vat_matches_standard_material_at_zero_deformation() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut app) = try_headless_app() else {
        return;
    };
    app.add_systems(Update, spin);
    let world = app.world_mut();

    // Two cameras render the same frame: one sees the control cube (layer 1), the other the VAT
    // cube (layer 2). Shared props and the light are on both layers. Same frame means the same
    // TAA jitter, time and pose, so the images can be compared directly.
    let control_layer = RenderLayers::layer(1);
    let vat_layer = RenderLayers::layer(2);
    let both = control_layer.clone().with(2);
    let (eye, look_at) = (Vec3::new(2.0, 2.0, 3.0), Vec3::ZERO);
    let control_target = spawn_camera(world, eye, look_at, true, control_layer.clone());
    let vat_target = spawn_camera(world, eye, look_at, true, vat_layer.clone());
    spawn_light(world, both.clone());

    const FRAMES: u32 = 2;
    let mesh_asset = test_mesh(FRAMES * 2);
    let vat_texture = world
        .resource_mut::<Assets<Image>>()
        .add(identity_vat_texture(&mesh_asset, FRAMES));
    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh_asset);
    let normal_map = world.resource_mut::<Assets<Image>>().add(normal_map());
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            normal_map_texture: Some(normal_map),
            ..default()
        });
    let remap = world.resource_mut::<Assets<RemapInfo>>().add(RemapInfo {
        os_remap: OsRemap {
            min: [-1.0; 3],
            max: [1.0; 3],
            frames: FRAMES,
        },
        animations: default(),
    });
    let clip = world
        .resource_mut::<Assets<VatAnimationClip>>()
        .add(VatAnimationClip {
            start_frame: 0,
            end_frame: 1,
            frame_rate: 1.0,
            looping: false,
        });

    // Ground receiving the cube's shadow, and a sphere casting a shadow onto the cube.
    let ground_mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(Plane3d::default().mesh().size(6.0, 6.0));
    let ground_material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(Color::srgb(0.8, 0.8, 0.8));
    world.spawn((
        Mesh3d(ground_mesh),
        MeshMaterial3d(ground_material.clone()),
        Transform::from_xyz(0.0, -0.5, 0.0),
        both.clone(),
    ));
    let sphere = world.resource_mut::<Assets<Mesh>>().add(Sphere::new(0.3));
    world.spawn((
        Mesh3d(sphere),
        MeshMaterial3d(ground_material),
        Transform::from_xyz(0.3, 1.6, 0.0),
        both,
    ));

    world.spawn((
        Mesh3d(mesh.clone()),
        MeshMaterial3d(material.clone()),
        Spinning,
        control_layer,
    ));
    let vat = world
        .spawn((
            Mesh3d(mesh),
            MeshMaterial3d(material),
            VatAnimator::new(remap, vat_texture, clip),
            Spinning,
            vat_layer,
        ))
        .id();

    run_until(&mut app, 60, |world| {
        world
            .get::<MeshMaterial3d<VatStandardMaterial>>(vat)
            .is_some()
    });
    run_frames(&mut app, SETTLE_FRAMES);
    let frames = capture_all(
        &mut app,
        &[
            (&control_target, "zero_deformation_control"),
            (&vat_target, "zero_deformation_vat"),
        ],
    );

    assert_no_errors();
    let d = diff(&frames[0], &frames[1]);
    assert!(
        d.mean < 1.0 && d.bad_fraction < 0.002,
        "VAT render differs from StandardMaterial render: mean {:.3}/255, {:.2}% pixels off (see target/render_tests/zero_deformation_*.png)",
        d.mean,
        d.bad_fraction * 100.0
    );
}

#[test]
fn fox_animates_on_gpu_and_pauses() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(mut app) = try_headless_app() else {
        return;
    };
    let world = app.world_mut();
    // No TAA here: its per-frame jitter would make even a paused fox differ slightly.
    let target = spawn_camera(
        world,
        Vec3::new(0.0, 1.0, 2.2),
        Vec3::new(0.0, 0.4, 0.0),
        false,
        RenderLayers::default(),
    );
    spawn_light(world, RenderLayers::default());

    let assets = world.resource::<AssetServer>().clone();
    let remap: Handle<RemapInfo> = assets.load("models/vat/Fox-remap_info.json");
    let texture: Handle<Image> = assets.load("models/vat/Fox_vat.exr");
    let clip: Handle<VatAnimationClip> = assets.load("models/vat/Fox-remap_info.json#Run");
    let scene = assets.load(GltfAssetLabel::Scene(0).from_asset("models/vat/Fox.glb"));
    let fox = world
        .spawn((
            WorldAssetRoot(scene),
            Transform::from_scale(Vec3::splat(0.01)),
            VatAnimator::new(remap, texture.clone(), clip),
        ))
        .id();

    run_until(&mut app, 600, |world| {
        world
            .query_filtered::<Entity, With<MeshMaterial3d<VatStandardMaterial>>>()
            .iter(world)
            .count()
            > 0
    });

    run_frames(&mut app, SETTLE_FRAMES);
    let playing_a = capture(&mut app, &target, "fox_playing_a");
    run_frames(&mut app, 15);
    let playing_b = capture(&mut app, &target, "fox_playing_b");

    let world = app.world_mut();
    let now = *world.resource::<Time>();
    world.get_mut::<VatAnimator>(fox).unwrap().pause(&now);
    run_frames(&mut app, SETTLE_FRAMES);
    let paused_a = capture(&mut app, &target, "fox_paused_a");
    run_frames(&mut app, 15);
    let paused_b = capture(&mut app, &target, "fox_paused_b");

    assert_no_errors();
    let fox_texture = app
        .world()
        .resource::<Assets<Image>>()
        .get(&texture)
        .expect("fox texture loaded");
    assert_eq!(
        fox_texture.texture_descriptor.format,
        TextureFormat::Rgba16Unorm,
        "EXR must be compacted before the fox is drawn"
    );
    assert!(
        fox_texture.data.is_none(),
        "CPU copy must be dropped after upload"
    );
    let clear = app
        .world()
        .resource::<ClearColor>()
        .0
        .to_srgba()
        .to_u8_array();
    let drawn = drawn_pixels(&playing_a, [clear[0], clear[1], clear[2]]);
    assert!(drawn > 500, "fox not drawn: {drawn} non-background pixels");

    let playing = diff(&playing_a, &playing_b);
    assert!(
        playing.mean > 0.5,
        "fox did not animate: mean diff {:.3}/255",
        playing.mean
    );
    let paused = diff(&paused_a, &paused_b);
    assert!(
        paused.mean < 0.2,
        "paused fox still moves: mean diff {:.3}/255",
        paused.mean
    );
}

// ---------- crossfades ----------

#[cfg(feature = "blending")]
mod blending {
    use super::*;
    use crate::{blend::is_blend_pipeline, material::VatStandardMaterial};
    use bevy::render::{
        RenderApp,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{CachedPipelineState, PipelineCache, PipelineDescriptor},
    };

    type WorldEdit = Box<dyn FnOnce(&mut World) + Send + Sync>;

    /// Changes applied in the next frame's `Update`, where user code would make them.
    #[derive(Resource, Default)]
    struct WorldEdits(Vec<WorldEdit>);

    fn apply_world_edits(world: &mut World) {
        for edit in core::mem::take(&mut world.resource_mut::<WorldEdits>().0) {
            edit(world);
        }
    }

    fn try_blend_app() -> Option<App> {
        let mut app = try_headless_app()?;
        app.init_resource::<WorldEdits>()
            .add_systems(Update, apply_world_edits);
        Some(app)
    }

    /// Runs a frame that applies `edit` in `Update`.
    fn edit(app: &mut App, edit: impl FnOnce(&mut World) + Send + Sync + 'static) {
        app.world_mut()
            .resource_mut::<WorldEdits>()
            .0
            .push(Box::new(edit));
        app.update();
    }

    /// Calls `change` with `entity`'s animator and transitions and this frame's time.
    fn change(
        world: &mut World,
        entity: Entity,
        change: impl FnOnce(&mut VatAnimator, &mut VatTransitions, &Time),
    ) {
        let time = *world.resource::<Time>();
        let mut query = world.query::<(&mut VatAnimator, &mut VatTransitions)>();
        let (mut animator, mut transitions) = query.get_mut(world, entity).unwrap();
        change(&mut animator, &mut transitions, &time);
    }

    /// The test cube's assets: a texture whose frame `n` shifts it by `x_offsets[n]` along X.
    struct Cube {
        mesh: Handle<Mesh>,
        material: Handle<StandardMaterial>,
        texture: Handle<Image>,
        remap: Handle<RemapInfo>,
    }

    fn cube(world: &mut World, x_offsets: &[f32]) -> Cube {
        let frames = x_offsets.len() as u32;
        let mesh = test_mesh(frames * 2);
        let texture = vat_texture(&mesh, x_offsets);
        Cube {
            texture: world.resource_mut::<Assets<Image>>().add(texture),
            mesh: world.resource_mut::<Assets<Mesh>>().add(mesh),
            material: world
                .resource_mut::<Assets<StandardMaterial>>()
                .add(StandardMaterial::default()),
            remap: world.resource_mut::<Assets<RemapInfo>>().add(RemapInfo {
                os_remap: OsRemap {
                    min: [-1.0; 3],
                    max: [1.0; 3],
                    frames,
                },
                animations: default(),
            }),
        }
    }

    fn add_clip(
        world: &mut World,
        start_frame: u32,
        end_frame: u32,
        frame_rate: f32,
        looping: bool,
    ) -> Handle<VatAnimationClip> {
        world
            .resource_mut::<Assets<VatAnimationClip>>()
            .add(VatAnimationClip {
                start_frame,
                end_frame,
                frame_rate,
                looping,
            })
    }

    fn spawn_vat(
        world: &mut World,
        cube: &Cube,
        animator: VatAnimator,
        layers: RenderLayers,
    ) -> Entity {
        world
            .spawn((
                Mesh3d(cube.mesh.clone()),
                MeshMaterial3d(cube.material.clone()),
                animator,
                VatTransitions::new(),
                layers,
            ))
            .id()
    }

    fn wait_for_vat_materials(app: &mut App, meshes: &[Entity]) {
        let meshes = meshes.to_vec();
        run_until(app, 60, move |world| {
            meshes.iter().all(|&mesh| {
                world
                    .get::<MeshMaterial3d<VatStandardMaterial>>(mesh)
                    .is_some()
            })
        });
    }

    #[test]
    fn mid_fade_pose_is_the_mix_of_both_clips() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut app) = try_blend_app() else {
            return;
        };
        let world = app.world_mut();
        let control_layer = RenderLayers::layer(1);
        let vat_layer = RenderLayers::layer(2);
        let (eye, look_at) = (Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO);
        // TAA compiles the blend prepass with motion vectors and normals.
        let control_target = spawn_camera(world, eye, look_at, true, control_layer.clone());
        let vat_target = spawn_camera(world, eye, look_at, true, vat_layer.clone());
        spawn_light(world, control_layer.clone().with(2));

        // `from` plays frames 1 -> 2 (X -0.6 -> -0.4), `to` frames 3 -> 4 (X 0.4 -> 0.6).
        let cube = cube(world, &[0.0, -0.6, -0.4, 0.4, 0.6]);
        let fade = FRAME * 12;
        let from = add_clip(world, 0, 2, 2.0, false);
        let to = add_clip(world, 2, 4, 2.0 / fade.as_secs_f32(), false);
        // Paused half-way between its frames, so the outgoing pose is X -0.5 throughout.
        let animator = VatAnimator::new(cube.remap.clone(), cube.texture.clone(), from)
            .with_elapsed(0.5)
            .paused();
        let vat = spawn_vat(world, &cube, animator, vat_layer);
        let control = world
            .spawn((
                Mesh3d(cube.mesh.clone()),
                MeshMaterial3d(cube.material.clone()),
                control_layer,
            ))
            .id();
        wait_for_vat_materials(&mut app, &[vat]);
        run_frames(&mut app, 2);

        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                transitions.play(animator, to, fade, time);
            });
        });
        // Half-way: `to` half-way between its frames (X 0.5) at weight 0.5.
        run_frames(&mut app, 5);
        edit(&mut app, move |world| {
            change(world, vat, |animator, _, time| animator.pause(time));
        });
        let world = app.world_mut();
        let time = *world.resource::<Time>();
        let weight = world
            .get::<VatTransitions>(vat)
            .unwrap()
            .outgoing_weight(&time);
        let progress = world.get::<VatAnimator>(vat).unwrap().elapsed(&time) / fade.as_secs_f32();
        assert!((weight - 0.5).abs() < 0.01 && (progress - 0.5).abs() < 0.01);
        let to_x = 0.4 + 0.2 * progress.clamp(0.0, 1.0);
        let expected_x = to_x * (1.0 - weight) - 0.5 * weight;
        world.get_mut::<Transform>(control).unwrap().translation.x = expected_x;

        run_frames(&mut app, SETTLE_FRAMES);
        let frames = capture_all(
            &mut app,
            &[
                (&control_target, "fade_mid_control"),
                (&vat_target, "fade_mid_vat"),
            ],
        );
        assert_no_errors();
        let d = diff(&frames[0], &frames[1]);
        assert!(
            d.mean < 1.0 && d.bad_fraction < 0.002,
            "mid-fade pose differs from a cube at X {expected_x}: mean {:.3}/255, {:.2}% pixels off (see target/render_tests/fade_mid_*.png)",
            d.mean,
            d.bad_fraction * 100.0
        );
    }

    #[test]
    fn held_blend_renders_the_mix_of_both_clips_and_stays() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut app) = try_blend_app() else {
            return;
        };
        let world = app.world_mut();
        let control_layer = RenderLayers::layer(1);
        let vat_layer = RenderLayers::layer(2);
        let (eye, look_at) = (Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO);
        // No TAA: its jitter would make two captures of a still pose differ.
        let control_target = spawn_camera(world, eye, look_at, false, control_layer.clone());
        let vat_target = spawn_camera(world, eye, look_at, false, vat_layer.clone());
        spawn_light(world, control_layer.clone().with(2));

        // `walk` holds frames 1 -> 2 half-way (X -0.5); `run` covers frames 3 -> 4 (X 0.4 -> 0.6).
        let cube = cube(world, &[0.0, -0.6, -0.4, 0.4, 0.6]);
        let walk = add_clip(world, 0, 2, 2.0, false);
        let run = add_clip(world, 2, 4, 2.0, false);
        // Speed 0 holds both clips still while the weight moves; the blended clip inherits it.
        let animator = VatAnimator::new(cube.remap.clone(), cube.texture.clone(), walk)
            .with_elapsed(0.5)
            .with_speed(0.0);
        let vat = spawn_vat(world, &cube, animator, vat_layer);
        let control = world
            .spawn((
                Mesh3d(cube.mesh.clone()),
                MeshMaterial3d(cube.material.clone()),
                control_layer,
            ))
            .id();
        wait_for_vat_materials(&mut app, &[vat]);
        run_frames(&mut app, 2);

        // `run` half-way (X 0.5) at 0.3, over a ramp that ends between two frames.
        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                transitions
                    .blend(animator, run, 0.3, FRAME * 5 / 2, time)
                    .seek(0.5, time);
            });
        });
        let expected_x = -0.5 * 0.7 + 0.5 * 0.3;
        let world = app.world_mut();
        world.get_mut::<Transform>(control).unwrap().translation.x = expected_x;

        run_frames(&mut app, SETTLE_FRAMES);
        let weight = app
            .world()
            .get::<VatTransitions>(vat)
            .unwrap()
            .blend_weight(app.world().resource::<Time>());
        assert_eq!(weight, 0.3);
        let frames = capture_all(
            &mut app,
            &[
                (&control_target, "blend_held_control"),
                (&vat_target, "blend_held_vat"),
            ],
        );
        run_frames(&mut app, 20);
        let later = capture(&mut app, &vat_target, "blend_held_vat_later");

        assert_no_errors();
        let d = diff(&frames[0], &frames[1]);
        assert!(
            d.mean < 1.0 && d.bad_fraction < 0.002,
            "held blend differs from a cube at X {expected_x}: mean {:.3}/255, {:.2}% pixels off (see target/render_tests/blend_held_*.png)",
            d.mean,
            d.bad_fraction * 100.0
        );
        let drift = diff(&frames[1], &later).mean;
        assert!(
            drift < 0.1,
            "a held blend changed over 20 frames: mean {drift:.3}/255"
        );
    }

    #[test]
    fn frozen_pose_renders_like_the_live_fade_it_froze() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut app) = try_blend_app() else {
            return;
        };
        let world = app.world_mut();
        let target = spawn_camera(
            world,
            Vec3::new(0.0, 2.0, 4.0),
            Vec3::ZERO,
            false,
            RenderLayers::default(),
        );
        spawn_light(world, RenderLayers::default());

        // Every frame its own position, so picking the wrong one shows.
        let offsets: Vec<f32> = (0..10).map(|n| -0.9 + 0.2 * n as f32).collect();
        let cube = cube(world, &offsets);
        // Outgoing: frame 7 (two thirds through its own frames 5..=8). Incoming: a loop at its
        // start, whose first pose is stored at its end, frame 4. Speed 0 holds both still while
        // the weight falls.
        let outgoing = add_clip(world, 4, 8, 4.0, false);
        let incoming = add_clip(world, 0, 4, 4.0, true);
        let next = add_clip(world, 8, 9, 4.0, false);
        let animator = VatAnimator::new(cube.remap.clone(), cube.texture.clone(), outgoing)
            .with_elapsed(2.0 / 3.0)
            .with_speed(0.0);
        let vat = spawn_vat(world, &cube, animator, RenderLayers::default());
        wait_for_vat_materials(&mut app, &[vat]);
        run_frames(&mut app, SETTLE_FRAMES);
        let before = capture(&mut app, &target, "fade_freeze_before");

        let fade = FRAME * 10;
        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                transitions.play(animator, incoming, fade, time);
            });
        });
        run_frames(&mut app, 6);
        edit(&mut app, move |world| {
            change(world, vat, |animator, _, time| animator.pause(time));
        });
        let weight = app
            .world()
            .get::<VatTransitions>(vat)
            .unwrap()
            .outgoing_weight(app.world().resource::<Time>());
        assert!(weight > 0.1 && weight < 0.9, "weight {weight}");
        run_frames(&mut app, SETTLE_FRAMES);
        let live = capture(&mut app, &target, "fade_freeze_live");

        // Interrupt, and pause at once so the frozen pose stays at full weight.
        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                transitions.play(animator, next, fade, time);
                animator.pause(time);
            });
        });
        run_frames(&mut app, SETTLE_FRAMES);
        let frozen = capture(&mut app, &target, "fade_freeze_frozen");

        assert_no_errors();
        assert!(
            diff(&before, &live).mean > 0.5,
            "the live fade must look different from the outgoing pose alone"
        );
        let d = diff(&live, &frozen);
        assert!(
            d.mean < 0.2,
            "frozen pose differs from the live fade: mean {:.3}/255 (see target/render_tests/fade_freeze_*.png)",
            d.mean
        );
    }

    /// The blend material's pipelines in the render world's cache: how many, and how many of them
    /// are compiled.
    fn blend_pipelines(app: &App) -> (usize, usize) {
        let cache = app.sub_app(RenderApp).world().resource::<PipelineCache>();
        let blend: Vec<_> = cache
            .pipelines()
            .filter(|pipeline| match &pipeline.descriptor {
                PipelineDescriptor::RenderPipelineDescriptor(descriptor) => {
                    is_blend_pipeline(descriptor)
                }
                _ => false,
            })
            .collect();
        let compiled = blend
            .iter()
            .filter(|pipeline| matches!(pipeline.state, CachedPipelineState::Ok(_)))
            .count();
        (blend.len(), compiled)
    }

    #[test]
    fn a_blend_at_weight_zero_compiles_the_pipelines_of_the_first_fade() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // Rendering stays on this thread, so the render world's pipeline cache can be read.
        let Some(mut app) =
            try_headless_app_with(|plugins| plugins.disable::<PipelinedRenderingPlugin>())
        else {
            return;
        };
        app.init_resource::<WorldEdits>()
            .add_systems(Update, apply_world_edits);
        let world = app.world_mut();
        // TAA adds the prepass pipelines with motion vectors and normals; the light, shadows.
        spawn_camera(
            world,
            Vec3::new(0.0, 2.0, 4.0),
            Vec3::ZERO,
            true,
            RenderLayers::default(),
        );
        spawn_light(world, RenderLayers::default());
        let cube = cube(world, &[0.0, -0.6, -0.4, 0.4, 0.6]);
        let walk = add_clip(world, 0, 2, 2.0, true);
        let run = add_clip(world, 2, 4, 2.0, true);
        let animator = VatAnimator::new(cube.remap.clone(), cube.texture.clone(), walk);
        let vat = spawn_vat(world, &cube, animator, RenderLayers::default());
        wait_for_vat_materials(&mut app, &[vat]);
        run_frames(&mut app, 2);
        assert_eq!(blend_pipelines(&app).0, 0, "nothing has blended yet");

        // While loading: the animator's own clip at weight 0 puts the mesh on the blend material.
        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                let clip = animator.current_clip().clone();
                transitions.blend(animator, clip, 0.0, Duration::ZERO, time);
            });
        });
        for frame in 0.. {
            let (total, compiled) = blend_pipelines(&app);
            if total > 0 && compiled == total {
                break;
            }
            assert!(frame < 20, "not compiled: {compiled} of {total}");
            app.update();
        }
        run_frames(&mut app, 2);
        let ready = blend_pipelines(&app);
        assert_eq!(ready.0, ready.1, "every blend pipeline is compiled");

        // Done loading; later, the mesh's first fade.
        edit(&mut app, move |world| {
            change(world, vat, |_, transitions, time| {
                transitions.stop_blend(Duration::ZERO, time);
            });
        });
        run_frames(&mut app, 2);
        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                transitions.play(animator, run, FRAME * 10, time);
            });
        });
        let fading = app.world().get::<VatTransitions>(vat).unwrap().is_fading();
        run_frames(&mut app, 3);

        assert_no_errors();
        assert!(fading);
        assert_eq!(
            blend_pipelines(&app),
            ready,
            "the first fade needed a pipeline the blend did not compile"
        );
    }

    #[test]
    fn plugin_systems_are_ordered_against_every_system_of_a_default_app() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut app) = try_blend_app() else {
            return;
        };
        app.update();
        let unordered = crate::blend::tests::unordered_conflicts(&app);
        assert!(
            unordered.is_empty(),
            "systems conflicting with the plugin's are unordered: {unordered:#?}"
        );
    }

    #[test]
    fn finished_fade_renders_like_no_fade() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut app) = try_blend_app() else {
            return;
        };
        let world = app.world_mut();
        let faded_layer = RenderLayers::layer(1);
        let plain_layer = RenderLayers::layer(2);
        let (eye, look_at) = (Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO);
        let faded_target = spawn_camera(world, eye, look_at, false, faded_layer.clone());
        let plain_target = spawn_camera(world, eye, look_at, false, plain_layer.clone());
        spawn_light(world, faded_layer.clone().with(2));

        let offsets: Vec<f32> = (0..10).map(|n| -0.9 + 0.2 * n as f32).collect();
        let cube = cube(world, &offsets);
        let walk = add_clip(world, 0, 4, 3.0, true);
        let run = add_clip(world, 4, 9, 5.0, true);
        let animator = VatAnimator::new(cube.remap.clone(), cube.texture.clone(), walk);
        let faded = spawn_vat(world, &cube, animator.clone(), faded_layer);
        let plain = spawn_vat(world, &cube, animator, plain_layer);
        wait_for_vat_materials(&mut app, &[faded, plain]);
        run_frames(&mut app, 2);

        edit(&mut app, move |world| {
            change(world, faded, |animator, transitions, time| {
                transitions.play(animator, run.clone(), FRAME * 10, time);
            });
            change(world, plain, |animator, _, time| animator.play(run, time));
        });
        run_frames(&mut app, 20);
        edit(&mut app, move |world| {
            for entity in [faded, plain] {
                change(world, entity, |animator, _, time| animator.pause(time));
            }
        });
        assert!(
            app.world()
                .get::<MeshMaterial3d<VatStandardMaterial>>(faded)
                .is_some(),
            "back on the plain material"
        );
        run_frames(&mut app, SETTLE_FRAMES);
        let frames = capture_all(
            &mut app,
            &[
                (&faded_target, "fade_finished_faded"),
                (&plain_target, "fade_finished_plain"),
            ],
        );
        assert_no_errors();
        let d = diff(&frames[0], &frames[1]);
        assert!(
            d.mean < 0.2,
            "a finished fade renders differently: mean {:.3}/255 (see target/render_tests/fade_finished_*.png)",
            d.mean
        );
    }

    /// A VAT texture that leaves `mesh` in place, where frame `n` has the mesh's normals times
    /// `normal_signs[n]`. `Rgba16Float` holds the only values used, 0, 0.5 and 1, exactly, so
    /// opposite normals cancel exactly when mixed half and half.
    fn signed_normals_texture(mesh: &Mesh, normal_signs: &[f32]) -> Image {
        let Some(VertexAttributeValues::Float32x3(normals)) =
            mesh.attribute(Mesh::ATTRIBUTE_NORMAL)
        else {
            panic!("mesh has no normals");
        };
        let half = |v: f32| -> [u8; 2] {
            let bits: u16 = if v == 0.0 {
                0x0000
            } else if v == 0.5 {
                0x3800
            } else if v == 1.0 {
                0x3c00
            } else {
                panic!("{v} is not 0, 0.5 or 1");
            };
            bits.to_le_bytes()
        };
        let mut data = Vec::new();
        for _ in normal_signs {
            for _ in normals {
                data.extend([0.5, 0.5, 0.5, 1.0].into_iter().flat_map(half));
            }
        }
        for sign in normal_signs {
            for [x, y, z] in normals {
                // Bevy (x, y, z) -> Blender (x, -z, y), then [-1, 1] -> [0, 1].
                let n = Vec3::new(*x, -*z, *y) * *sign * 0.5 + 0.5;
                data.extend([n.x, n.y, n.z, 1.0].into_iter().flat_map(half));
            }
        }
        Image::new(
            Extent3d {
                width: normals.len() as u32,
                height: normal_signs.len() as u32 * 2,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba16Float,
            default(),
        )
    }

    #[test]
    fn frozen_pose_of_opposite_normals_is_lit_like_one_of_them() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut app) = try_blend_app() else {
            return;
        };
        let world = app.world_mut();
        let layers = [1, 2, 3].map(RenderLayers::layer);
        let (eye, look_at) = (Vec3::new(0.0, 2.0, 4.0), Vec3::ZERO);
        let targets = layers
            .clone()
            .map(|layer| spawn_camera(world, eye, look_at, false, layer));
        let all = layers[0].clone().with(2).with(3);
        spawn_light(world, all.clone());
        // Lights the opposite normals too, so only a broken normal gets no direct light.
        world.spawn((
            DirectionalLight {
                color: Color::srgb(0.3, 0.5, 1.0),
                illuminance: 10_000.0,
                ..default()
            },
            Transform::from_xyz(-3.0, -8.0, -2.0).looking_at(Vec3::ZERO, Vec3::Y),
            all,
        ));

        // Frame 1 has the cube's normals, frame 2 the opposite ones, frame 3 the cube's again.
        let mesh = test_mesh(8);
        let texture = signed_normals_texture(&mesh, &[1.0, 1.0, -1.0, 1.0]);
        let cube = Cube {
            texture: world.resource_mut::<Assets<Image>>().add(texture),
            mesh: world.resource_mut::<Assets<Mesh>>().add(mesh),
            material: world
                .resource_mut::<Assets<StandardMaterial>>()
                .add(StandardMaterial::default()),
            remap: world.resource_mut::<Assets<RemapInfo>>().add(RemapInfo {
                os_remap: OsRemap {
                    min: [-1.0; 3],
                    max: [1.0; 3],
                    frames: 4,
                },
                animations: default(),
            }),
        };
        // One-frame clips: each holds the frame after its start.
        let [same, opposite, next] =
            [0, 1, 2].map(|start| add_clip(world, start, start + 1, 1.0, false));
        let animator = |clip: &Handle<VatAnimationClip>| {
            VatAnimator::new(cube.remap.clone(), cube.texture.clone(), clip.clone())
        };
        let vat = spawn_vat(world, &cube, animator(&same), layers[0].clone());
        let controls = [
            spawn_vat(world, &cube, animator(&same), layers[1].clone()),
            spawn_vat(world, &cube, animator(&opposite), layers[2].clone()),
        ];
        wait_for_vat_materials(&mut app, &[vat, controls[0], controls[1]]);
        run_frames(&mut app, 2);

        // Interrupted at weight 0.5 exactly, the fade freezes both frames half and half.
        let fade = FRAME * 10;
        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                transitions.play(animator, opposite, fade, time);
            });
        });
        run_frames(&mut app, 4);
        edit(&mut app, move |world| {
            change(world, vat, |animator, transitions, time| {
                transitions.play(animator, next, FRAME * 8, time);
            });
        });

        let weight = |app: &App| {
            app.world()
                .get::<VatTransitions>(vat)
                .unwrap()
                .outgoing_weight(app.world().resource::<Time>())
        };
        let pause = |app: &mut App| {
            edit(app, move |world| {
                change(world, vat, |animator, _, time| animator.pause(time));
            });
        };
        let names = [
            "fade_cancel_vat",
            "fade_cancel_same",
            "fade_cancel_opposite",
        ];
        // One capture per target: `capture_all` returns its images in arrival order. The state is
        // paused, so every frame shows the same.
        let capture_state = |app: &mut App, suffix: &str| {
            run_frames(app, SETTLE_FRAMES);
            [0, 1, 2].map(|i| capture(app, &targets[i], &format!("{}_{suffix}", names[i])))
        };

        run_frames(&mut app, 1);
        pause(&mut app);
        let heavy = weight(&app);
        let above = capture_state(&mut app, "above");
        let again = capture(&mut app, &targets[0], "fade_cancel_vat_above_again");

        edit(&mut app, move |world| {
            change(world, vat, |animator, _, time| animator.resume(time));
        });
        run_frames(&mut app, 2);
        pause(&mut app);
        let light = weight(&app);
        let below = capture_state(&mut app, "below");

        assert_no_errors();
        assert!(
            heavy > 0.5 && light < 0.5 && light > 0.0,
            "weights {heavy}, {light}"
        );
        let controls_differ = diff(&above[1], &above[2]).mean;
        assert!(
            controls_differ > 5.0,
            "the two normals must light the cube differently: mean {controls_differ:.3}/255"
        );
        for (label, frames) in [("above 0.5", &above), ("below 0.5", &below)] {
            let (same, opposite) = (diff(&frames[0], &frames[1]), diff(&frames[0], &frames[2]));
            assert!(
                same.mean < 0.5 || opposite.mean < 0.5,
                "weight {label}: the frozen pose is lit like neither normal: mean {:.3}/255 and {:.3}/255 (see target/render_tests/fade_cancel_*.png)",
                same.mean,
                opposite.mean
            );
        }
        let flicker = diff(&above[0], &again).mean;
        assert!(
            flicker < 0.1,
            "two captures of one state differ: mean {flicker:.3}/255"
        );
    }
}
