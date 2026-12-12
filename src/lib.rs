#![doc = include_str!("../README.md")]
#![warn(missing_docs)]

/// Asset types for VAT, including animations and remapping info.
pub mod asset;
/// Crossfades between VAT clips, and blends of two clips at a held weight.
#[cfg(feature = "blending")]
pub mod blend;
/// Core data components and structs for VAT playback.
pub mod data;
/// Material extension for rendering VAT meshes.
pub mod material;
/// Bevy plugin integration for OpenVAT.
pub mod plugin;
/// Systems for auto-setup and updating VAT animations.
pub mod system;
/// Compaction of loaded VAT textures.
pub mod texture;

/// Prelude module containing commonly used types and components.
pub mod prelude {
    pub use crate::asset::{OsRemap, RemapInfo, VatAnimationClip};
    #[cfg(feature = "blending")]
    pub use crate::blend::{
        VatBlendLayer, VatFadingFrom, VatPipelineCompilation, VatPlayback, VatTransitionFinished,
        VatTransitions,
    };
    pub use crate::data::{VatAnimator, VatAnimatorOf, VatClipFinished};
    pub use crate::material::OpenVatExtension;
    pub use crate::plugin::{OpenVatPlugin, VatSystems};
}

#[cfg(test)]
mod render_tests;
