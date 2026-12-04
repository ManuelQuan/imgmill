use core::fmt;
use std::num::NonZeroU32;

use crate::{Axis, error::ImageError, error::InvalidParamKind};

/// Non-zero 2D image dimensions (in pixels).
///
/// A private [`NonZeroU32`] field guarantees at the type level that any `Dimensions`
/// instance satisfies `width >= 1 && height >= 1`, preventing geometric scaling
/// and division-by-zero checks from being scattered throughout the codebase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dimensions {
    width: NonZeroU32,
    height: NonZeroU32,
}

impl Dimensions {
    pub fn new(width: u32, height: u32) -> Result<Self, ImageError> {
        let w = NonZeroU32::new(width).ok_or_else(|| {
            ImageError::invalid_param(InvalidParamKind::ZeroDimension {
                axis: Axis::Width,
                width,
                height,
            })
        })?;

        let h = NonZeroU32::new(height).ok_or_else(|| {
            ImageError::invalid_param(InvalidParamKind::ZeroDimension {
                axis: Axis::Height,
                width,
                height,
            })
        })?;

        Ok(Self {
            width: w,
            height: h,
        })
    }

    #[must_use]
    pub const fn from_non_zero(width: NonZeroU32, height: NonZeroU32) -> Self {
        Self { width, height }
    }

    #[must_use]
    pub const fn width(self) -> u32 {
        self.width.get()
    }

    #[must_use]
    pub const fn width_nz(self) -> NonZeroU32 {
        self.width
    }

    #[must_use]
    pub const fn height(self) -> u32 {
        self.height.get()
    }

    #[must_use]
    pub const fn height_nz(self) -> NonZeroU32 {
        self.height
    }

    #[must_use]
    pub const fn total_pixels(self) -> u64 {
        (self.width.get() as u64) * (self.height.get() as u64)
    }
}

impl fmt::Display for Dimensions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.width.get(), self.height.get())
    }
}

/// In-memory pixel format, uniformly normalized to tight 8-bit RGB or RGBA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Rgb8,
    Rgba8,
}

impl PixelFormat {
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
        }
    }

    #[must_use]
    pub const fn has_alpha(self) -> bool {
        match self {
            Self::Rgb8 => false,
            Self::Rgba8 => true,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Rgb8 => "Rgb8",
            Self::Rgba8 => "Rgba8",
        }
    }
}

/// Core domain image representation, owning its pixel buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    dimensions: Dimensions,
    format: PixelFormat,
    pixels: Vec<u8>,
}

impl Image {
    /// Computes the exact byte length required for the given dimensions and pixel format using overflow-checked multiplication.
    ///
    /// Returns [`ImageError::InvalidParam`] if `usize` multiplication overflows under 32-bit architectures or with excessively large dimensions, and never silently wraps around.
    pub fn expected_byte_len(
        dimensions: Dimensions,
        format: PixelFormat,
    ) -> Result<usize, ImageError> {
        let w = usize::try_from(dimensions.width()).map_err(|_| {
            ImageError::invalid_param(InvalidParamKind::DimensionExceedsPlatformUsize {
                axis: Axis::Width,
                value: dimensions.width(),
            })
        })?;

        let h = usize::try_from(dimensions.height()).map_err(|_| {
            ImageError::invalid_param(InvalidParamKind::DimensionExceedsPlatformUsize {
                axis: Axis::Height,
                value: dimensions.height(),
            })
        })?;

        let bpp = format.bytes_per_pixel();
        w.checked_mul(h)
            .and_then(|px| px.checked_mul(bpp))
            .ok_or_else(|| {
                ImageError::invalid_param(InvalidParamKind::BufferSizeOverflow {
                    width: dimensions.width(),
                    height: dimensions.height(),
                    bytes_per_pixel: bpp,
                })
            })
    }

    /// Constructs an [`Image`] by taking ownership of the raw packed pixel buffer (zero whole-image copy).
    ///
    /// Returns [`ImageError::InvalidParam`] if `pixels.len()` does not match `expected_byte_len(dimensions, format)` or if the byte length calculation overflows.
    pub fn from_raw(
        dimensions: Dimensions,
        format: PixelFormat,
        pixels: Vec<u8>,
    ) -> Result<Self, ImageError> {
        let expected = Self::expected_byte_len(dimensions, format)?;

        if pixels.len() != expected {
            return Err(ImageError::invalid_param(
                InvalidParamKind::BufferLengthMismatch {
                    width: dimensions.width(),
                    height: dimensions.height(),
                    format_name: format.label(),
                    expected,
                    actual: pixels.len(),
                },
            ));
        }
        Ok(Self {
            dimensions,
            format,
            pixels,
        })
    }

    pub fn from_rgb_pixels(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, ImageError> {
        let dimensions = Dimensions::new(width, height)?;
        Self::from_raw(dimensions, PixelFormat::Rgb8, pixels)
    }

    pub fn from_rgba_pixels(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, ImageError> {
        let dimensions = Dimensions::new(width, height)?;
        Self::from_raw(dimensions, PixelFormat::Rgba8, pixels)
    }

    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.pixels
    }

    #[must_use]
    pub fn into_raw(self) -> Vec<u8> {
        self.pixels
    }
}
