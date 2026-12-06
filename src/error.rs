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

/// Specific reasons for format detection, decoding, or encoding failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeOrFormatKind {
    /// Missing or blank file extension (e.g. `""`, `"   "`, `"."`).
    MissingExtension,
    /// File extension is not in the supported `JPEG / PNG / WebP` set.
    UnsupportedExtension { ext: String },
    /// Content magic-byte sniffing failed to recognize an image format (corrupt or non-image data).
    UnrecognizedContent,
    /// Magic bytes matched a known format (e.g. BMP, GIF, TIFF) outside the supported allowlist.
    UnsupportedContentFormat { format_name: String },
    /// Image header declared a zero width or height.
    InvalidHeaderDimensions { width: u32, height: u32 },
    /// Encoded image payload is corrupt or the underlying decoder failed.
    DecodingFailed { detail: String },
    /// The underlying image encoder failed while writing output.
    EncodingFailed { detail: String },
    /// The underlying codec encountered an unsupported feature or color layout.
    UnsupportedFeature { detail: String },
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
            Self::UnrecognizedContent => f.write_str(
                "unable to detect image format from content (corrupt file or unsupported format)",
            ),
            Self::UnsupportedContentFormat { format_name } => write!(
                f,
                "unsupported image content format `{format_name}`; supported formats: JPEG, PNG, WebP"
            ),
            Self::InvalidHeaderDimensions { width, height } => {
                write!(f, "invalid image header dimensions ({width}x{height})")
            }
            Self::DecodingFailed { detail } => {
                write!(f, "image data corrupt or decode failed: {detail}")
            }
            Self::EncodingFailed { detail } => write!(f, "image encoding failed: {detail}"),
            Self::UnsupportedFeature { detail } => {
                write!(f, "unsupported image feature or color layout: {detail}")
            }
        }
    }
}

/// Resource limit categories reported by the underlying decoder (isolating `image::error::LimitErrorKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoderLimitKind {
    /// Image width or height exceeded the decoder limit.
    Dimension,
    /// Estimated allocation exceeded the decoder memory budget.
    InsufficientMemory,
    /// The decoder does not support the requested limit configuration.
    Unsupported,
    /// Fallback arm because `LimitErrorKind` is `#[non_exhaustive]`.
    Other,
}

/// Specific reasons for invalid call arguments or violated domain invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvalidParamKind {
    /// `Dimensions::new` rejected a `0` width or `0` height.
    ZeroDimension { axis: Axis, width: u32, height: u32 },
    /// Width/height exceeds platform `usize` in `Image::expected_byte_len` (e.g., 32-bit targets).
    DimensionExceedsPlatformUsize { axis: Axis, value: u32 },
    /// `usize` multiplication overflow occurred for `w * h * bpp` in `Image::expected_byte_len`.
    BufferSizeOverflow {
        width: u32,
        height: u32,
        bytes_per_pixel: usize,
    },
    /// Pixel buffer byte length in `Image::from_raw` does not match dimensions and pixel format.
    BufferLengthMismatch {
        width: u32,
        height: u32,
        format_name: &'static str,
        expected: usize,
        actual: usize,
    },
    /// `ResizeOptions::validate`: neither `--width` nor `--height` was provided in `fit` mode.
    FitMissingBothDimensions,
    /// `ResizeOptions::validate`: `exact` mode requires both `--width` and `--height`.
    ExactMissingDimension,
    /// `ops::to_non_zero_u32`: proportional scaling result exceeds `u32::MAX`.
    TargetDimensionOverflow { axis: Axis, computed: u128 },
    /// `ops::to_non_zero_u32`: computed target dimension is `0`.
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

/// Specific reasons for image processing failures or safety limit rejections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProcessingOrLimitKind {
    /// `DecodeLimits::validate_dimensions`: single edge exceeded the configured maximum (default: `16,384 px`).
    AxisExceedsLimit { axis: Axis, actual: u32, max: u32 },
    /// `DecodeLimits::validate_dimensions`: total pixel count exceeded the configured maximum (default: `100,000,000`).
    TotalPixelsExceedLimit {
        width: u32,
        height: u32,
        actual: u64,
        max: u64,
    },
    /// Decoder header reported total pixel bytes exceeding `max_alloc_bytes` (default: `512 MiB`).
    AllocExceedsLimit { required_bytes: u64, max_bytes: u64 },
    /// Underlying `image::Limits` rejected the image during header parsing or decoding.
    DecoderLimit {
        kind: DecoderLimitKind,
        detail: String,
    },
    /// `ops::resize_image`: failed to construct a read-only `ImageBuffer` slice view.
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
            Self::AllocExceedsLimit {
                required_bytes,
                max_bytes,
            } => write!(
                f,
                "decode buffer {required_bytes} bytes exceeds limit ({max_bytes} bytes)"
            ),
            Self::DecoderLimit { kind, detail } => {
                write!(f, "decoder limit ({kind:?}) triggered: {detail}")
            }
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

/// Specific reasons for input file access or metadata failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InputIoKind {
    /// Opening the input file or reading its metadata failed (preserving the OS error string).
    OpenOrStatFailed { reason: String },
    /// The input path points to a directory rather than an image file.
    IsDirectory,
    /// The input path is neither a regular file nor a directory (e.g., broken link or special file).
    NotRegularFile,
}

impl fmt::Display for InputIoKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenOrStatFailed { reason } => write!(f, "{reason}"),
            Self::IsDirectory => {
                f.write_str("path points to a directory rather than an image file")
            }
            Self::NotRegularFile => f.write_str("path is not a regular readable file"),
        }
    }
}

/// Specific reasons for output path safety rejections or persistence I/O failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputSafetyKind {
    /// Output path ends with `/` or `\`, indicating a directory rather than a file name.
    TrailingPathSeparator,
    /// Output path has no valid final file name component (e.g. `..` or `/`).
    MissingFileName,
    /// Output parent directory does not exist or cannot be accessed (parent dirs are never auto-created).
    ParentDirMissingOrInaccessible { parent: PathBuf, reason: String },
    /// Output parent path exists, but is not a directory.
    ParentNotDirectory { parent: PathBuf },
    /// Output path points to an existing directory.
    TargetIsDirectory,
    /// Input and output resolve to the same file (forbidden even when `--overwrite` is enabled).
    SameInputOutputPath,
    /// Output file already exists and `--overwrite` was not specified.
    TargetAlreadyExists,
    /// Creating the same-directory temp file, flushing, or persisting the output failed.
    WriteOrPersistFailed { reason: String },
}

impl fmt::Display for OutputSafetyKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TrailingPathSeparator => {
                f.write_str("output path cannot end with a path separator")
            }
            Self::MissingFileName => f.write_str("output path has no valid file name"),
            Self::ParentDirMissingOrInaccessible { parent, reason } => write!(
                f,
                "output parent directory `{}` does not exist or is inaccessible: {reason}",
                parent.display()
            ),
            Self::ParentNotDirectory { parent } => {
                write!(f, "output parent `{}` is not a directory", parent.display())
            }
            Self::TargetIsDirectory => f.write_str("output path points to an existing directory"),
            Self::SameInputOutputPath => f.write_str(
                "input and output refer to the same file (in-place overwrite is forbidden even with `--overwrite`)",
            ),
            Self::TargetAlreadyExists => {
                f.write_str("output file already exists; pass `--overwrite` to replace it")
            }
            Self::WriteOrPersistFailed { reason } => write!(f, "{reason}"),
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
/// The sole public error type for the `imgmill` core library.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ImageError {
    /// Input file open, read, or metadata errors.
    #[error("failed to read input file `{}`: {kind}", path.display())]
    InputIo { path: PathBuf, kind: InputIoKind },

    /// Format recognition, decoding, or encoding errors.
    #[error("{}", format_decode_or_format_en(.path.as_ref(), .kind))]
    DecodeOrFormat {
        path: Option<PathBuf>,
        kind: DecodeOrFormatKind,
    },

    /// Call argument or domain invariant errors (mapped to CLI exit code `2`).
    #[error("invalid parameter or data contract: {0}")]
    InvalidParam(InvalidParamKind),

    /// Image processing or decompression-bomb safety limit errors.
    #[error("processing failed or safety limit triggered: {0}")]
    ProcessingOrLimit(ProcessingOrLimitKind),

    /// Output path safety interceptions or write/persist I/O errors.
    #[error("cannot write output `{}`: {kind}", path.display())]
    OutputSafetyOrIo {
        path: PathBuf,
        kind: OutputSafetyKind,
    },
}

impl ImageError {
    pub fn input_io(path: impl Into<PathBuf>, kind: InputIoKind) -> Self {
        Self::InputIo {
            path: path.into(),
            kind,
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

    pub fn output_safety_or_io(path: impl Into<PathBuf>, kind: OutputSafetyKind) -> Self {
        Self::OutputSafetyOrIo {
            path: path.into(),
            kind,
        }
    }

    /// Maps each error category to its CLI exit code (`2` for invalid parameters, `1` for runtime/I/O/safety errors).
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
                ImageError::input_io(
                    "missing.png",
                    InputIoKind::OpenOrStatFailed {
                        reason: "No such file or directory".to_string(),
                    },
                ),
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
                ImageError::output_safety_or_io("out.png", OutputSafetyKind::TargetAlreadyExists),
                1_u8,
                "--overwrite",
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
