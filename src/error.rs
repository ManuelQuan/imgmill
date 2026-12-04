use std::fmt;
use std::path::PathBuf;
use thiserror::Error;

/// Image or parameter dimension axis (to distinguish width/height error locations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    Width,
    Height,
}

impl fmt::Display for Axis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Width => f.write_str("width"),
            Self::Height => f.write_str("height"),
        }
    }
}

/// Specific reasons for format recognition and encoding/decoding
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeOrFormatKind {
    /// Missing a valid file extension (e.g., `""`, `"   "`, `"."`)
    MissingExtension,
    /// Extension not in supported list (`JPEG / PNG / WebP`) (saving the normalized original extension).
    UnsupportedExtension { ext: String },
}

impl fmt::Display for DecodeOrFormatKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingExtension => f.write_str(
                "missing file extension; supported formats: JPEG (.jpg/.jpeg), PNG (.png), WebP (.webp)",
            ),
            Self::UnsupportedExtension { ext } => write!(
                f,
                "unsupported format extension `.{ext}`; supported formats: JPEG (.jpg/.jpeg), PNG (.png), WebP (.webp)"
            ),
        }
    }
}

/// Specific reasons for call arguments or domain invariants
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidParamKind {
    /// `Dimensions::new` intercepts a `0` width or `0` height.
    ZeroDimension { axis: Axis, width: u32, height: u32 },
    /// Width/height exceeds platform `usize` in `Image::expected_byte_len` (e.g., 32-bit).
    DimensionExceedsPlatformUsize { axis: Axis, value: u32 },
    /// `usize` multiplication overflow occurred for `w * h * bpp` in `Image::expected_byte_len`.
    BufferSizeOverflow {
        width: u32,
        height: u32,
        bytes_per_pixel: usize,
    },
    /// Pixel buffer byte length in `Image::from_raw` mismatches the expected dimensions/format.
    BufferLengthMismatch {
        width: u32,
        height: u32,
        format_name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// `ResizeOptions::validate`: neither `--width` nor `--height` is provided in `fit` mode.
    FitMissingBothDimensions,
    /// `ResizeOptions::validate`: `exact` mode requires both `--width` and `--height`.
    ExactMissingDimension,
    /// `ops::to_non_zero_u32`: the calculated result of proportional scaling exceeds `u32::MAX`.
    TargetDimensionOverflow { axis: Axis, computed: u128 },
    /// `ops::to_non_zero_u32`: the calculated target dimension is `0`.
    TargetDimensionZero { axis: Axis },
}

impl fmt::Display for InvalidParamKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension {
                axis,
                width,
                height,
            } => write!(
                f,
                "image {axis} must be greater than 0 (got {width}x{height})"
            ),
            Self::DimensionExceedsPlatformUsize { axis, value } => {
                write!(f, "image {axis} ({value}) exceeds platform usize range")
            }
            Self::BufferSizeOverflow {
                width,
                height,
                bytes_per_pixel,
            } => write!(
                f,
                "pixel buffer size overflow for {width}x{height} x {bytes_per_pixel} B/px"
            ),
            Self::BufferLengthMismatch {
                width,
                height,
                format_name,
                expected,
                actual,
            } => write!(
                f,
                "pixel buffer length mismatch for {width}x{height} ({format_name}): expected {expected} bytes, got {actual}"
            ),
            Self::FitMissingBothDimensions => {
                f.write_str("`fit` mode requires at least `--width` or `--height`")
            }
            Self::ExactMissingDimension => {
                f.write_str("`exact` mode requires both `--width` and `--height`")
            }
            Self::TargetDimensionOverflow { axis, computed } => {
                write!(f, "computed target {axis} ({computed} px) exceeds u32::MAX")
            }
            Self::TargetDimensionZero { axis } => {
                write!(f, "computed target {axis} must be greater than 0 px")
            }
        }
    }
}

/// Specific reasons for image processing and security limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessingOrLimitKind {
    /// `DecodeLimits::validate_dimensions`: Single-side pixel dimension exceeds the upper limit.
    AxisExceedsLimit { axis: Axis, actual: u32, max: u32 },
    /// `DecodeLimits::validate_dimensions`: Total pixel count exceeds the upper limit.
    TotalPixelsExceedLimit {
        width: u32,
        height: u32,
        actual: u64,
        max: u64,
    },
    /// `ops::resize_image`: failed to construct a read-only view of the `ImageBuffer`.
    PixelViewBuildFailed {
        width: u32,
        height: u32,
        byte_len: usize,
    },
}

impl fmt::Display for ProcessingOrLimitKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AxisExceedsLimit { axis, actual, max } => {
                write!(f, "image {axis} ({actual} px) exceeds limit ({max} px)")
            }
            Self::TotalPixelsExceedLimit {
                width,
                height,
                actual,
                max,
            } => write!(
                f,
                "total pixel count {actual} ({width}x{height}) exceeds limit ({max})"
            ),
            Self::PixelViewBuildFailed {
                width,
                height,
                byte_len,
            } => write!(
                f,
                "failed to construct pixel view for {width}x{height} ({byte_len} bytes)"
            ),
        }
    }
}

/// Formats `DecodeOrFormat` error messages, maintaining clear readability in both scenarios with and without a path.
fn format_decode_or_format_en(path: Option<&PathBuf>, kind: &DecodeOrFormatKind) -> String {
    match path {
        Some(p) => format!("image format or codec error (`{}`): {kind}", p.display()),
        None => format!("image format or codec error: {kind}"),
    }
}

/// The only public error type for the `imgmill` core library.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ImageError {
    /// Input file read I/O errors (e.g., file not found, path is a directory, permission denied)
    #[error("failed to read input file `{}`: {reason}", path.display())]
    InputIo { path: PathBuf, reason: String },

    /// Format recognition or encoding/decoding failed.
    #[error("{}", format_decode_or_format_en(.path.as_ref(), .kind))]
    DecodeOrFormat {
        path: Option<PathBuf>,
        kind: DecodeOrFormatKind,
    },

    /// Call arguments or domain invariant errors (CLI maps to exit code `2`).
    #[error("invalid parameter or data contract: {0}")]
    InvalidParam(InvalidParamKind),

    /// Image processing or security limit errors.
    #[error("processing failed or safety limit triggered: {0}")]
    ProcessingOrLimit(ProcessingOrLimitKind),

    /// Output path security interception or write I/O errors.
    #[error("cannot write output `{}`: {detail}", path.display())]
    OutputSafetyOrIo { path: PathBuf, detail: String },
}

impl ImageError {
    pub fn input_io(path: impl Into<PathBuf>, reason: impl Into<String>) -> Self {
        Self::InputIo {
            path: path.into(),
            reason: reason.into(),
        }
    }

    pub fn decode_or_format(path: Option<PathBuf>, kind: DecodeOrFormatKind) -> Self {
        Self::DecodeOrFormat { path, kind }
    }

    pub fn invalid_param(kind: InvalidParamKind) -> Self {
        Self::InvalidParam(kind)
    }

    pub fn processing_or_limit(kind: ProcessingOrLimitKind) -> Self {
        Self::ProcessingOrLimit(kind)
    }

    pub fn output_safety_or_io(path: impl Into<PathBuf>, detail: impl Into<String>) -> Self {
        Self::OutputSafetyOrIo {
            path: path.into(),
            detail: detail.into(),
        }
    }

    #[must_use]
    pub const fn suggested_exit_code(&self) -> u8 {
        match self {
            Self::InvalidParam(_) => 2,
            Self::InputIo { .. }
            | Self::DecodeOrFormat { .. }
            | Self::ProcessingOrLimit(_)
            | Self::OutputSafetyOrIo { .. } => 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_classification_display_and_exit_code_mapping() {
        let cases = [
            (
                ImageError::input_io("missing.png", "No such file or directory"),
                1_u8,
                "missing.png",
            ),
            (
                ImageError::decode_or_format(
                    Some(PathBuf::from("out.bmp")),
                    DecodeOrFormatKind::UnsupportedExtension {
                        ext: "bmp".to_string(),
                    },
                ),
                1_u8,
                "out.bmp",
            ),
            (
                ImageError::decode_or_format(None, DecodeOrFormatKind::MissingExtension),
                1_u8,
                "JPEG",
            ),
            (
                ImageError::invalid_param(InvalidParamKind::FitMissingBothDimensions),
                2_u8,
                "--width",
            ),
            (
                ImageError::processing_or_limit(ProcessingOrLimitKind::AxisExceedsLimit {
                    axis: Axis::Width,
                    actual: 20_000,
                    max: 16_384,
                }),
                1_u8,
                "16384",
            ),
            (
                ImageError::output_safety_or_io("out.png", "target already exists"),
                1_u8,
                "out.png",
            ),
        ];

        for (err, expected_code, expected_substr) in cases {
            let rendered = err.to_string();
            assert!(!rendered.is_empty(), "Display output should not be empty");
            assert!(
                rendered.contains(expected_substr),
                "message `{rendered}` should contain `{expected_substr}`"
            );
            assert_eq!(err.suggested_exit_code(), expected_code);
        }

        let dyn_err: &dyn std::error::Error =
            &ImageError::invalid_param(InvalidParamKind::ExactMissingDimension);
        assert!(dyn_err.source().is_none());
    }
}
