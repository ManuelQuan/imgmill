use std::fmt;

use crate::error::{Axis, DecodeOrFormatKind, ImageError, ProcessingOrLimitKind};
use crate::model::image::Dimensions;

/// Supported container formats for image decoding and encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    /// JPEG format (`.jpg` / `.jpeg`).
    Jpeg,
    /// PNG format (`.png`).
    Png,
    /// WebP format (`.webp`; lossless encoding in pure Rust).
    Webp,
}

impl Format {
    /// Parses a [`Format`] case-insensitively from a file extension (with or without a leading `.`).
    ///
    /// Returns [`ImageError::DecodeOrFormat`] if the extension is empty or unsupported.
    pub fn from_extension(ext: &str) -> Result<Self, ImageError> {
        let trimmed = ext.trim();
        let normalized = trimmed.strip_prefix('.').unwrap_or(trimmed);
        if normalized.is_empty() {
            return Err(ImageError::decode_or_format(
                None,
                DecodeOrFormatKind::MissingExtension,
            ));
        }
        if normalized.eq_ignore_ascii_case("jpg") || normalized.eq_ignore_ascii_case("jpeg") {
            Ok(Self::Jpeg)
        } else if normalized.eq_ignore_ascii_case("png") {
            Ok(Self::Png)
        } else if normalized.eq_ignore_ascii_case("webp") {
            Ok(Self::Webp)
        } else {
            Err(ImageError::decode_or_format(
                None,
                DecodeOrFormatKind::UnsupportedExtension {
                    ext: normalized.to_string(),
                },
            ))
        }
    }

    /// Returns the canonical lowercase file extension without a leading dot.
    #[must_use]
    pub const fn canonical_extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
            Self::Webp => "webp",
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Jpeg => f.write_str("JPEG"),
            Self::Png => f.write_str("PNG"),
            Self::Webp => f.write_str("WebP"),
        }
    }
}

/// Explicit metadata handling policy during image encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MetadataPolicy {
    /// Strip all embedded metadata (EXIF, GPS, XMP, ICC profiles, and PNG text chunks).
    #[default]
    StripAll,
}

/// Resource limits applied before and during image decoding to guard against decompression bombs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeLimits {
    /// Maximum allowed image width in pixels (default: `16_384`).
    pub max_width: u32,
    /// Maximum allowed image height in pixels (default: `16_384`).
    pub max_height: u32,
    /// Maximum allowed total pixel count (default: `100_000_000`).
    pub max_total_pixels: u64,
    /// Maximum decoder allocation budget in bytes (default: `512 MiB`).
    pub max_alloc_bytes: u64,
}

impl DecodeLimits {
    /// Default maximum image width (`16,384 px`).
    pub const DEFAULT_MAX_WIDTH: u32 = 16_384;
    /// Default maximum image height (`16,384 px`).
    pub const DEFAULT_MAX_HEIGHT: u32 = 16_384;
    /// Default maximum total pixel count (`100,000,000 px`).
    pub const DEFAULT_MAX_TOTAL_PIXELS: u64 = 100_000_000;
    /// Default maximum decoder allocation (`512 MiB`).
    pub const DEFAULT_MAX_ALLOC_BYTES: u64 = 512 * 1024 * 1024;

    /// Validates parsed [`Dimensions`] against width, height, and total pixel limits.
    pub fn validate_dimensions(&self, dims: Dimensions) -> Result<(), ImageError> {
        if dims.width() > self.max_width {
            return Err(ImageError::processing_or_limit(
                ProcessingOrLimitKind::AxisExceedsLimit {
                    axis: Axis::Width,
                    actual: dims.width(),
                    max: self.max_width,
                },
            ));
        }
        if dims.height() > self.max_height {
            return Err(ImageError::processing_or_limit(
                ProcessingOrLimitKind::AxisExceedsLimit {
                    axis: Axis::Height,
                    actual: dims.height(),
                    max: self.max_height,
                },
            ));
        }
        let total = dims.total_pixels();
        if total > self.max_total_pixels {
            return Err(ImageError::processing_or_limit(
                ProcessingOrLimitKind::TotalPixelsExceedLimit {
                    width: dims.width(),
                    height: dims.height(),
                    actual: total,
                    max: self.max_total_pixels,
                },
            ));
        }
        Ok(())
    }
}

impl Default for DecodeLimits {
    fn default() -> Self {
        Self {
            max_width: Self::DEFAULT_MAX_WIDTH,
            max_height: Self::DEFAULT_MAX_HEIGHT,
            max_total_pixels: Self::DEFAULT_MAX_TOTAL_PIXELS,
            max_alloc_bytes: Self::DEFAULT_MAX_ALLOC_BYTES,
        }
    }
}
