use std::num::NonZeroU32;

use crate::error::{ImageError, InvalidParamKind};
use crate::model::format::{Format, MetadataPolicy};
use crate::model::image::Dimensions;

/// Geometry behavior when resizing an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ResizeMode {
    /// Preserve aspect ratio within target bounds; accepts width, height, or both; never upscales unless `allow_upscale` is enabled.
    #[default]
    Fit,
    /// Stretch or shrink to the exact target dimensions regardless of aspect ratio; requires both `width` and `height`.
    Exact,
}

/// Resampling filter quality preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ResizeFilter {
    /// Nearest-neighbor sampling (fastest, preserves sharp pixel edges).
    Fast,
    /// Bilinear (`Triangle`) sampling balancing speed and quality.
    Balanced,
    /// Lanczos3 sampling for highest downscale quality (default).
    #[default]
    High,
}

/// Parameters controlling a single-image resize operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizeOptions {
    /// Target width in pixels (optional in `Fit`, required in `Exact`).
    pub width: Option<NonZeroU32>,
    /// Target height in pixels (optional in `Fit`, required in `Exact`).
    pub height: Option<NonZeroU32>,
    /// Resize geometry mode (default: [`ResizeMode::Fit`]).
    pub mode: ResizeMode,
    /// In `Fit` mode, allow enlarging images smaller than the target bounds (default: `false`).
    pub allow_upscale: bool,
    /// Interpolation filter preset (default: [`ResizeFilter::High`]).
    pub filter: ResizeFilter,
}

impl Default for ResizeOptions {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            mode: ResizeMode::Fit,
            allow_upscale: false,
            filter: ResizeFilter::High,
        }
    }
}

impl ResizeOptions {
    /// Validates option combinations according to the active [`ResizeMode`].
    pub fn validate(&self) -> Result<(), ImageError> {
        match self.mode {
            ResizeMode::Fit => {
                if self.width.is_none() && self.height.is_none() {
                    return Err(ImageError::invalid_param(
                        InvalidParamKind::FitMissingBothDimensions,
                    ));
                }
                Ok(())
            }
            ResizeMode::Exact => {
                if self.width.is_none() || self.height.is_none() {
                    return Err(ImageError::invalid_param(
                        InvalidParamKind::ExactMissingDimension,
                    ));
                }
                Ok(())
            }
        }
    }
}

/// Structured summary of a completed resize operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizeSummary {
    /// Source image dimensions.
    pub input_dimensions: Dimensions,
    /// Output image dimensions.
    pub output_dimensions: Dimensions,
    /// Detected input format.
    pub input_format: Format,
    /// Encoded output format.
    pub output_format: Format,
    /// Active metadata handling policy.
    pub metadata_policy: MetadataPolicy,
    /// `true` when an `Rgba8` image had its alpha channel stripped for JPEG output.
    pub alpha_stripped: bool,
}
