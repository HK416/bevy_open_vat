use bevy::asset::{AssetEventSystems, load_internal_asset, uuid_handle};
use bevy::{pbr::ExtendedMaterial, prelude::*};

use crate::asset::{RemapInfo, RemapInfoAssetLoader};
use crate::material::OpenVatExtension;
use crate::system::{
    auto_setup_vat_materials, link_vat_meshes, track_clip_finish, update_instance_data,
    update_vat_aabbs,
};
use crate::texture::compact_vat_textures;

/// Handle for the main OpenVAT PBR shader.
pub const OPENVAT_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("d4909c30-b350-4ae2-b003-b03b7adcb66d");
/// Handle for the OpenVAT prepass shader.
pub const OPENVAT_PREPASS_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("460afec2-b2d7-4ba3-9858-026997e63d4d");
/// Handle for the common OpenVAT shader utilities.
pub const OPENVAT_COMMON_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("a1b2c3d4-e5f6-7890-abcd-ef1234567890");

/// The plugin's systems in [`PostUpdate`], where playback state is sent to the GPU: they write
/// the instance data of every VAT mesh and trigger [`VatClipFinished`], and with the `blending`
/// feature they bring crossfades and blends up to date and move the meshes showing one to their
/// blend material.
///
/// Change playback (the [`VatAnimator`] methods, and those of `VatPlayback` and `VatTransitions`
/// such as `play`, `blend` and `stop_blend`) before this set for the change to be shown this
/// frame; a change made after it is shown a frame later. Anywhere in [`Update`] is before it. A
/// system in [`PostUpdate`] that changes playback must be ordered `.before(VatSystems)` or
/// `.after(VatSystems)`, never left unordered.
///
/// [`VatClipFinished`]: crate::data::VatClipFinished
/// [`VatAnimator`]: crate::data::VatAnimator
#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone)]
pub struct VatSystems;

/// Main plugin for OpenVAT, setting up assets, materials, and systems.
pub struct OpenVatPlugin;

impl Plugin for OpenVatPlugin {
    fn build(&self, app: &mut App) {
        load_internal_asset!(
            app,
            OPENVAT_COMMON_SHADER_HANDLE,
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/shaders/openvat_common.wesl"
            ),
            |source, _| Shader::from_wesl(source, "embedded://bevy_open_vat/openvat_common.wesl")
        );

        load_internal_asset!(
            app,
            OPENVAT_SHADER_HANDLE,
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/shaders/openvat_pbr.wesl"
            ),
            |source, _| Shader::from_wesl(source, "embedded://bevy_open_vat/openvat_pbr.wesl")
        );

        load_internal_asset!(
            app,
            OPENVAT_PREPASS_SHADER_HANDLE,
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/assets/shaders/openvat_prepass.wesl"
            ),
            |source, _| Shader::from_wesl(source, "embedded://bevy_open_vat/openvat_prepass.wesl")
        );

        type Plugin = MaterialPlugin<ExtendedMaterial<StandardMaterial, OpenVatExtension>>;
        app.init_asset::<RemapInfo>()
            .init_asset::<crate::asset::VatAnimationClip>()
            .register_asset_loader(RemapInfoAssetLoader)
            .add_plugins(Plugin::default())
            .add_systems(
                Update,
                (
                    compact_vat_textures,
                    link_vat_meshes,
                    auto_setup_vat_materials,
                    update_vat_aabbs,
                )
                    .chain(),
            )
            // Buffer writes must land before this frame's asset events are flushed,
            // otherwise the render world sees them a frame after the matching `MeshTag` changes.
            // The set's systems read clip events, so all see a load on the same (next) frame.
            .configure_sets(PostUpdate, VatSystems.before(AssetEventSystems))
            .add_systems(
                PostUpdate,
                // A change made by a `VatClipFinished` observer shows from the next frame, always.
                (update_instance_data, track_clip_finish)
                    .chain()
                    .in_set(VatSystems),
            );

        #[cfg(feature = "blending")]
        crate::blend::build(app);
    }
}
