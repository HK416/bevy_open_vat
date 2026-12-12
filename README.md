# Bevy OpenVAT

[![Crates.io](https://img.shields.io/crates/v/bevy_open_vat.svg)](https://crates.io/crates/bevy_open_vat)
[![MIT/Apache 2.0](https://img.shields.io/badge/license-MIT%2FApache-blue.svg)](./LICENSE-MIT)
[![Bevy](https://img.shields.io/badge/Bevy-0.20-orange)](https://bevyengine.org/)

**Bevy OpenVAT** is a high-performance Vertex Animation Texture (VAT) plugin for the Bevy game engine. It enables rendering massive amounts of animated meshes with minimal CPU overhead by offloading animation processing to the vertex shader.

## Features

- **GPU-Powered Animation:** Decodes position and normal offsets directly in the vertex shader for maximum efficiency.
- **High Performance Instancing:** Uses `StorageBuffers` to render thousands of animated entities with few draw calls.
- **Smooth Interpolation:** Supports frame blending for fluid animation playback.
- **PBR Compatible:** Built on top of Bevy's `StandardMaterial`, fully supporting lighting, shadows, normal maps, vertex colors, motion vectors (TAA) and the depth pre-pass.
- **Flexible Control:** Per-entity play, pause, seek, and speed control without animation pops, plus one-shot clips with a `VatClipFinished` event.
- **Animation Blending:** Crossfade from one clip to the next, or hold two clips mixed at a fixed weight, with `VatTransitions`, at no cost to meshes that are not blending. Requires `features = ["blending"]`.

## Installation

| Bevy Version | Crate Version |
| :--- | :--- |
| `0.20` | `0.20` |
| `0.19` | `0.19` |
| `0.18` | `0.18` |

Add the following to your `Cargo.toml`:

```toml
[dependencies]
bevy = "0.20"
bevy_open_vat = "0.20"
```

Bevy 0.20 requires Rust 1.97.1 or newer.

The default `exr` feature enables Bevy's EXR image loader, which OpenVAT textures need. If your
VAT textures come in another format, disable it with `default-features = false`.

## Usage

1. Add the `OpenVatPlugin` to your Bevy app.
2. Load your JSON (`RemapInfo`), VAT texture (`Image`), and standard glTF models.
3. Add the `VatAnimator` component to the entity with the mesh and `StandardMaterial`. The plugin will automatically convert the material to a VAT-enabled material.

```rust,no_run
use bevy::prelude::*;
use bevy_open_vat::prelude::*;

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, OpenVatPlugin))
        // ... setup systems ...
        .run();
}

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
) {
    // Load assets
    let remap_info: Handle<RemapInfo> = asset_server.load("model_remap.json");
    let vat_texture: Handle<Image> = asset_server.load("model_vat.exr");
    let clip: Handle<VatAnimationClip> = asset_server.load("model_remap.json#AnimationName");

    // Spawn entity with VAT animator
    commands.spawn((
        Mesh3d(asset_server.load("model.gltf#Mesh0/Primitive0")),
        MeshMaterial3d::<StandardMaterial>(asset_server.load("model.gltf#Material0")),
        Transform::default(),
        // Add VatAnimator to automatically convert the material
        VatAnimator::new(remap_info, vat_texture, clip),
    ));
}
```

### Playback control

Animation time advances on the GPU, so change playback through the `VatAnimator` methods.
They re-anchor at the current time, so the animation continues from where it is instead of jumping.
Changes made in `Update` show the same frame. A `PostUpdate` system that changes playback must be
ordered against the `VatSystems` set: before it to show the same frame, after it for the next.

```rust
use bevy::prelude::*;
use bevy_open_vat::prelude::*;

fn control(time: Res<Time>, mut animators: Query<&mut VatAnimator>) {
    for mut animator in &mut animators {
        animator.pause(&time);                // hold the current frame
        animator.resume(&time);
        animator.set_speed(2.0, &time);       // negative values play backwards
        animator.seek(0.5, &time);            // seconds into the clip
        // animator.play(other_clip.clone(), &time); // switch clips and restart
    }
}
```

Use `VatAnimator::new(..).with_speed(1.5).with_elapsed(0.3)` to configure an animator at spawn,
for example to desynchronize a crowd. Clips with `"looping": false` hold their last frame and
trigger a `VatClipFinished` event on the entity when they end. It fires once per run: `play` and
`seek` start a new one, while pausing, resuming or changing the speed of a finished clip does not
trigger it again, unless a negative speed plays it back to its start. It is triggered after the
frame's GPU data is written, so a `play` made from its observer shows from the next frame.

### Scenes and hierarchies

When `VatAnimator` is added to a parent such as a glTF scene root, every descendant mesh with a
`StandardMaterial` is linked to it with `VatAnimatorOf` and reads its playback state. The meshes
get no animator of their own, so `Query<&mut VatAnimator>` only sees the parents; control playback
there. Meshes added under the parent later (for example equipment) are linked when they appear.

### Blending

With the `blending` feature, `VatTransitions` crossfades an animator from one clip to the next,
and holds a second clip mixed over the animator's at a fixed weight.

```toml
bevy_open_vat = { version = "0.20.1", features = ["blending"] }
```

Every `VatAnimator` gets a `VatTransitions` next to it automatically (on the scene root for a glTF
scene). Query the two together as `VatPlayback` and switch clips with its `play` instead of
`VatAnimator::play`. Every mesh linked to the animator fades with it. Read state through its
`animator` and `transitions` fields, which marks neither changed. `VatPlayback` borrows both
components mutably, so a system that only reads should query `(&VatAnimator, &VatTransitions)`
(or `VatPlaybackReadOnly`) to run alongside other readers. The same methods exist on
`VatTransitions` itself, taking the animator as an argument, for code that holds the two
components separately.

<!-- needs to be ignored since we can't enable features for doctests -->
```rust,ignore
use std::time::Duration;

use bevy::prelude::*;
use bevy_open_vat::prelude::*;

fn setup(mut commands: Commands, asset_server: Res<AssetServer>) {
    let remap_info: Handle<RemapInfo> = asset_server.load("model_remap.json");
    let vat_texture: Handle<Image> = asset_server.load("model_vat.exr");
    let walk = asset_server.load("model_remap.json#Walk");
    commands.spawn((
        WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("model.glb"))),
        VatAnimator::new(remap_info, vat_texture, walk),
    ));
}

fn start_running(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    asset_server: Res<AssetServer>,
    mut foxes: Query<VatPlayback>,
) {
    if keys.just_pressed(KeyCode::Space) {
        let run = asset_server.load("model_remap.json#Run");
        for mut fox in &mut foxes {
            // Plays `run` from its start while the pose shown now fades out over 0.25 s.
            fox.play(run.clone(), Duration::from_millis(250), &time);
        }
    }
}

fn say_when_done(finished: On<VatTransitionFinished>) {
    info!("{} now shows {:?} alone", finished.entity, finished.clip);
}
```

* **Immediate switch:** The animator plays the new clip from the call on, so `current_clip()`,
  `elapsed()` and `VatClipFinished` refer to it. The clip being faded out never finishes.
* **Fade:** The outgoing clip keeps playing as it did while its weight falls linearly from 1 to 0
  over the given duration. `Duration::ZERO` switches instantly and cancels a running fade.
* **Control during a fade:** Pausing the animator pauses the whole fade, and `set_speed` only
  changes the new clip. Switching clips with `VatAnimator::play` cuts the fade; `seek`, `pause`,
  `resume` and `set_speed` keep it.
* **Interruptions:** Calling `VatTransitions::play` during a fade starts the new fade from the
  pose on screen. If it mixes two poses, it is frozen and only approximate: each clip in it is
  rounded to its nearest baked frame, and only the two heaviest frames are kept.
* **Loading:** A fade to a clip that is still loading holds the outgoing pose at full weight until
  the clip loads. Fading out a clip that is not loaded switches instantly.
* **State:** `is_fading()`, `outgoing_weight(&time)` and `outgoing_clip()` (the clip faded out,
  while it plays on rather than as a frozen pose) report the fade.
* **End:** When the weight reaches 0, `VatTransitionFinished { entity, clip }` is triggered on the
  animator's entity, once, after the frame's GPU data is written (a `play` from its observer shows
  from the next frame). A fade cut short (`Duration::ZERO`, `VatAnimator::play` to another clip,
  another `play` or a `blend`, the removal of the animator or of `VatTransitions`) and a blend
  never trigger it.
* **Limits:** A fade has one outgoing pose, and its weight always falls linearly.

Only meshes that are fading or blending are drawn with a separate blend material, whose shader
reads both poses. For as long as the fade or blend lasts, such a mesh has a `MeshMaterial3d` of
that blend material instead of its `MeshMaterial3d<VatStandardMaterial>`, so a query for the
plain material component does not find it meanwhile. Every other mesh is drawn exactly as without
the feature.

Such a mesh has a `VatFadingFrom` component instead, whose `material()` is the plain material it
returns to. To change the material of a mesh whether it is fading or not, query both and insert the
new plain material; a fade goes on with it:

```rust,ignore
fn swap_material(
    meshes: Query<(Entity, Option<&MeshMaterial3d<VatStandardMaterial>>, Option<&VatFadingFrom>)>,
    mut commands: Commands,
) {
    for (mesh, plain, fading) in &meshes {
        let Some(current) = plain.map(|m| &m.0).or(fading.map(VatFadingFrom::material)) else {
            continue;
        };
        let replacement: Handle<VatStandardMaterial> = todo!("derive from `current`");
        commands.entity(mesh).insert(MeshMaterial3d(replacement));
    }
}
```

A material made by copying a VAT material needs an `instance` buffer of its own.

`VatTransitions` can be removed from an animator; it then cannot fade until one is added again.

The first time a mesh and material combination fades or blends, the blend material's pipelines have
to be compiled. On platforms where Bevy compiles pipelines in the background (not macOS or the web),
the `VatPipelineCompilation` resource chooses what happens meanwhile: `Blocking`, the default, waits
for them, which costs one stall but never leaves the mesh undrawn; `Async` never stalls, but the
mesh is missing until they are ready when its first fade or blend starts. Either lasts as long as
the compilation: a frame or two once the graphics driver has cached the shaders, and noticeably
longer the first time an application runs. Set it like any resource, for example with
`app.insert_resource(VatPipelineCompilation::Async)`; it can be changed at any time.

To compile them while loading instead, on any platform, blend the animator's own clip at weight 0,
which puts its meshes on the blend material, and stop the blend once loading is done. The meshes
must be in view for a frame or two for their pipelines to be requested; the compilation itself
then takes as long as it takes, waited for under `Blocking`, in the background under `Async` (with
the meshes missing until it is done).

```rust,ignore
transitions.blend(&animator, animator.current_clip().clone(), 0.0, Duration::ZERO, &time);
// Once loading is done:
transitions.stop_blend(Duration::ZERO, &time);
```

#### Blending two clips at a fixed weight

`blend` (of `VatPlayback`, or `VatTransitions`) mixes a second clip over the animator's and holds
it there, for example to walk at 70% and run at 30%, or to lean an idle toward a tired pose as a
character tires. `stop_blend` fades it out and ends it.

```rust,ignore
use std::time::Duration;

use bevy::prelude::*;
use bevy_open_vat::prelude::*;

#[derive(Resource)]
struct Effort {
    run: Handle<VatAnimationClip>,
    /// How much to run over the walk, from 0 to 1.
    weight: f32,
}

fn set_effort(
    time: Res<Time>,
    effort: Res<Effort>,
    mut foxes: Query<VatPlayback>,
) {
    if !effort.is_changed() {
        return;
    }
    for mut fox in &mut foxes {
        // The run mixed over the animator's walk, at its new weight 0.2 s from now, a bit faster.
        fox.blend(effort.run.clone(), effort.weight, Duration::from_millis(200), &time)
            .set_speed(1.2, &time);
    }
}

// Later: fox.stop_blend(Duration::from_millis(300), &time);
```

* **Held weight:** The weight moves linearly to the given value and stays there, at 0 too, until
  `stop_blend`. Calling `blend` again with the same clip moves the weight from where it is to a
  new value over the new duration; asking again for the value it already moves to, or rests at,
  changes nothing, so `blend` can be called every frame, and so can `stop_blend`. Another clip
  replaces the blend.
* **Own playback:** The blended clip plays from its start at the animator's speed. `blend` and
  `blend_layer_mut` return a `VatBlendLayer` whose `set_speed` and `seek` move it alone; the
  animator's own `set_speed` and `seek` leave it where it is. Pausing the animator pauses both.
* **Switching clips:** `VatAnimator::play` keeps the blend over the new clip.
  `VatTransitions::play` fades out of the blended pose (frozen, like an interrupted fade, if it
  mixes two clips) and ends the blend: a mesh shows at most two poses.
* **Taking it over:** To make the blended clip the animator's own, read `blend_elapsed(&time)`,
  then `VatTransitions::play` that clip and `seek` the animator to the position read: the clip
  goes on from where it was while the rest of the pose fades out. If the blended clip had a speed
  of its own, give the animator `blend_speed()` too.
* **Loading:** A blended clip that is not loaded shows nothing, and its weight starts moving once
  both it and the animator's clip are loaded.
* **State:** `blend_clip()`, `blend_weight(&time)`, `blend_target()` (the weight asked for),
  `blend_speed()` and `blend_elapsed(&time)` report the blend; `is_fading()`,
  `outgoing_weight(&time)` and `outgoing_clip()` only report fades started by `play`.
* **Cost:** The meshes stay on the blend material for as long as the blend lasts, at weight 0
  too, so stop a blend that is no longer needed.

Examples (run with `--features blending`):

* `examples/blend_crossfade.rs`: two foxes switch clips, one with a crossfade and one instantly.
* `examples/blend_one_shot.rs`: a one-shot clip over a loop, fading back on `VatClipFinished`.
* `examples/blend_crowd.rs`: a crowd of foxes, each crossfading at its own random times.
* `examples/blend_weight.rs`: a fox walking with a run mixed in at a weight, and a speed, set with
  the arrow keys.

### Rendering notes

* **Culling:** VAT meshes get a bounding box grown by the remap offset range, so frustum culling
  never drops a mesh whose animated pose leaves its rest-pose bounds.
* **Vertex compression:** Meshes using Bevy's vertex attribute compression (`Mesh::compress_*`)
  are supported, which can cut vertex bandwidth for large crowds.
* **Texture format:** The VAT texture is read with exact texel loads, so any float or unorm
  format works. An EXR loads as `Rgba32Float` with a CPU copy; the plugin converts it to
  `Rgba16Unorm` (OpenVAT data is normalized to [0, 1]) and drops the CPU copy, halving VRAM
  and freeing the RAM. Textures in any other format, such as KTX2, are used as they are.
* **Material snapshot:** The VAT material is built once from the `StandardMaterial` and the
  `RemapInfo` it finds; later changes to those assets are not propagated. Replace the
  `MeshMaterial3d<StandardMaterial>` to rebuild.

### Web support

On the web, only **WebGPU** is supported. Per-instance animation data is read from a storage
buffer in the vertex shader, which WebGL2 does not have, so with Bevy's default WebGL2 backend
VAT materials fail to build and nothing is drawn.

Enable Bevy's `webgpu` feature in your app and run it in a browser with WebGPU support:

```toml
[dependencies]
bevy = { version = "0.20", features = ["webgpu"] }
```

Bevy also requests a `.meta` file for every asset on the web; the resulting 404s are harmless,
or you can skip the lookup with `AssetPlugin { meta_check: AssetMetaCheck::Never, ..default() }`.

## Asset Preparation

To use this plugin, you need exported VAT assets. Typically, this includes:

1.  **Geometry (.glb or .gltf):** A static mesh with UV2 coordinates mapped for VAT lookup.
2.  **VAT Texture (.exr):** High-precision texture encoding vertex position (and optionally normal) offsets.
3.  **Remap Info (.json):** Metadata containing animation frame counts, bounding box info, and clip names.

> **Note:** Ensure your VAT textures are exported with settings compatible with your shader (e.g., coordinate system handling).

### Preparation
1. Install the **OpenVAT** plugin for Blender.

### Conversion Workflow
![Asset Workflow Example](https://raw.githubusercontent.com/hk416/bevy_open_vat/main/assets/image.png)

1.  **Load Model:** Open Blender and load the model file containing your animations.
2.  **NLA Setup:** In the NLA (Non-Linear Animation) editor, combine the animations you want to extract into a single continuous sequence.
3.  **Open Panel:** Open the OpenVAT panel (Press `N`).
4.  **Configure:** Select the target model and configuration options.
    > **Important:** You must manually set the **frame range** at the bottom of the panel to match your NLA sequence.
5.  **Export:** 1.  Generate/Export the VAT texture using the plugin.
    2.  Select the **preview model** generated by OpenVAT in the viewport.
    3.  Export this preview model to **glTF** format.

### Export Notes

* **Materials:** Models extracted directly by the OpenVAT tool often have stripped material data. We recommend exporting the generated **preview model** as glTF to maintain material slots.
* **glTF Settings:** When exporting the glTF, ensure the following data is **EXCLUDED** (unchecked):
    * Animation Data
    * Skinning Data

## Migrating

Upgrade notes between versions are in [MIGRATIONS.md](MIGRATIONS.md).

## License

This project is licensed under either of

 * Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
 * MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
