use std::{
    borrow::Cow,
    fs::{self, File},
    io::{BufReader, BufWriter, ErrorKind, Write},
    path::Path,
};

use image::{
    DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, ImageError as ExternalImageError,
    ImageFormat, ImageReader, Limits,
    codecs::{jpeg::JpegEncoder, png::PngEncoder, webp::WebPEncoder},
    error::{LimitErrorKind, UnsupportedErrorKind},
};
use tempfile::NamedTempFile;

use crate::error::{
    DecodeOrFormatKind, DecoderLimitKind, ImageError, InputIoKind, OutputSafetyKind,
    ProcessingOrLimitKind,
};
use crate::model::{
    DecodeLimits, Dimensions, Format, Image, MetadataPolicy, OutputPolicy, PixelFormat,
    ResizeOptions, ResizeSummary,
};
use crate::ops;

const JPEG_DEFAULT_QUALITY: u8 = 90;

/// End-to-end single-image resize pipeline.
///
/// Executes stages in fail-fast, increasing-cost order:
/// 1. `opts.validate()`: pure in-memory option validation (surfaces CLI exit code `2` before any I/O);
/// 2. `infer_output_format`: lexical output extension parsing;
/// 3. `validate_output_target`: lightweight metadata checks (input readability, parent dir, same-path, overwrite);
/// 4. `decode_image_with_limits`: magic-byte sniffing and bounded decoding into an owned [`Image`];
/// 5. `ops::resize_image`: pure in-memory resampling, followed by early `drop(src_img)` to lower peak memory;
/// 6. `encode_and_write_image`: re-encoding under [`MetadataPolicy`] and safe temp-file commit.
///
/// Prints nothing to stdout/stderr; returns structured [`ResizeSummary`] or typed [`ImageError`]
/// for the CLI presentation and exit-code layer to render.
pub fn resize_file(
    input_path: &Path,
    output_path: &Path,
    opts: &ResizeOptions,
    limits: &DecodeLimits,
    metadata_policy: MetadataPolicy,
    output_policy: OutputPolicy,
) -> Result<ResizeSummary, ImageError> {
    // Stage 1 (zero I/O): validate resize options so invalid-param errors (exit code 2) take precedence.
    opts.validate()?;

    // Stage 2 (zero I/O, lexical): infer target format from the output extension before touching disk.
    let output_format = infer_output_format(output_path)?;

    // Stage 3 (lightweight metadata preflight): reject missing inputs, missing parent dirs, same-path,
    // and disallowed overwrites before decoding pixels. Final no-clobber enforcement lives in stage 6.
    validate_output_target(input_path, output_path, output_policy)?;

    // Stage 4 (bounded decode): detect actual content format and decode within decompression-bomb limits.
    let (src_img, input_format) = decode_image_with_limits(input_path, limits)?;
    let input_dimensions = src_img.dimensions();

    // Stage 5 (pure in-memory resample): borrow source pixels zero-copy and build the resized `Image`.
    let resized_img = ops::resize_image(&src_img, opts)?;
    let output_dimensions = resized_img.dimensions();

    // Release the source pixel buffer before encoding (and potential alpha stripping) to reduce peak memory.
    drop(src_img);

    // Stage 6 (encode & safe commit): write to a same-directory temp file and commit atomically.
    let alpha_stripped = encode_and_write_image(
        &resized_img,
        output_path,
        output_format,
        metadata_policy,
        output_policy,
    )?;

    Ok(ResizeSummary {
        input_dimensions,
        output_dimensions,
        input_format,
        output_format,
        metadata_policy,
        alpha_stripped,
    })
}

/// Extracts and parses the target [`Format`] from an output file path.
///
/// Reuses [`Format::from_extension`] while:
/// 1. Rejecting missing or whitespace-only extensions as [`DecodeOrFormatKind::MissingExtension`];
/// 2. Attaching the concrete output path to any returned [`ImageError::DecodeOrFormat`].
pub fn infer_output_format(path: &Path) -> Result<Format, ImageError> {
    let ext = path
        .extension()
        .and_then(|os| os.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ImageError::decode_or_format(
                Some(path.to_path_buf()),
                DecodeOrFormatKind::MissingExtension,
            )
        })?;

    Format::from_extension(ext).map_err(|err| match err {
        ImageError::DecodeOrFormat { kind, .. } => {
            ImageError::decode_or_format(Some(path.to_path_buf()), kind)
        }
        other => other,
    })
}

/// Validates input readability, output parent directory existence, same-path prohibition,
/// and the configured overwrite policy before decoding or writing.
pub fn validate_output_target(
    input_path: &Path,
    output_path: &Path,
    policy: OutputPolicy,
) -> Result<(), ImageError> {
    let input_meta = fs::metadata(input_path).map_err(|e| {
        ImageError::input_io(
            input_path,
            InputIoKind::OpenOrStatFailed {
                reason: e.to_string(),
            },
        )
    })?;
    if input_meta.is_dir() {
        return Err(ImageError::input_io(input_path, InputIoKind::IsDirectory));
    }
    if !input_meta.is_file() {
        return Err(ImageError::input_io(
            input_path,
            InputIoKind::NotRegularFile,
        ));
    }

    let canon_in = fs::canonicalize(input_path).map_err(|e| {
        ImageError::input_io(
            input_path,
            InputIoKind::OpenOrStatFailed {
                reason: e.to_string(),
            },
        )
    })?;

    let (parent_dir, file_name) = split_validated_output_parent_and_name(output_path)?;
    let canon_parent = fs::canonicalize(parent_dir).map_err(|e| {
        ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::ParentDirMissingOrInaccessible {
                parent: parent_dir.to_path_buf(),
                reason: e.to_string(),
            },
        )
    })?;

    let candidate_out = canon_parent.join(file_name);

    match fs::symlink_metadata(output_path) {
        Ok(out_meta) => {
            let points_to_dir = out_meta.is_dir()
                || fs::metadata(output_path)
                    .map(|m| m.is_dir())
                    .unwrap_or(false);
            if points_to_dir {
                return Err(ImageError::output_safety_or_io(
                    output_path,
                    OutputSafetyKind::TargetIsDirectory,
                ));
            }

            let same_via_candidate = paths_refer_to_same_location(&canon_in, &candidate_out);
            let same_via_canon = fs::canonicalize(output_path)
                .map(|canon_out| paths_refer_to_same_location(&canon_in, &canon_out))
                .unwrap_or(false);

            if same_via_candidate || same_via_canon {
                return Err(ImageError::output_safety_or_io(
                    output_path,
                    OutputSafetyKind::SameInputOutputPath,
                ));
            }

            if !policy.overwrite {
                return Err(ImageError::output_safety_or_io(
                    output_path,
                    OutputSafetyKind::TargetAlreadyExists,
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            // Even when the target does not exist, still compare normalized keys (e.g., case differences on Windows).
            if paths_refer_to_same_location(&canon_in, &candidate_out) {
                return Err(ImageError::output_safety_or_io(
                    output_path,
                    OutputSafetyKind::SameInputOutputPath,
                ));
            }
            Ok(())
        }
        Err(e) => Err(ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::WriteOrPersistFailed {
                reason: e.to_string(),
            },
        )),
    }
}

/// Splits and validates an output path's existing parent directory and file name.
///
/// Missing parent directories are never created automatically.
fn split_validated_output_parent_and_name(
    output_path: &Path,
) -> Result<(&Path, &std::ffi::OsStr), ImageError> {
    // Reject paths ending in a separator so `Path::file_name()` cannot mistake a directory name for a file name.
    let raw = output_path.to_string_lossy();
    if raw.ends_with('/') || raw.ends_with('\\') {
        return Err(ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::TrailingPathSeparator,
        ));
    }

    let file_name = output_path.file_name().ok_or_else(|| {
        ImageError::output_safety_or_io(output_path, OutputSafetyKind::MissingFileName)
    })?;

    // Bare file names like `out.png` return `Some("")` from `parent()`; normalize that to `"."`.
    let parent_dir = match output_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };

    let parent_meta = fs::metadata(parent_dir).map_err(|e| {
        ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::ParentDirMissingOrInaccessible {
                parent: parent_dir.to_path_buf(),
                reason: e.to_string(),
            },
        )
    })?;
    if !parent_meta.is_dir() {
        return Err(ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::ParentNotDirectory {
                parent: parent_dir.to_path_buf(),
            },
        ));
    }

    Ok((parent_dir, file_name))
}

/// Compares two paths after normalizing separators, Windows verbatim prefixes, and platform case sensitivity.
fn paths_refer_to_same_location(a: &Path, b: &Path) -> bool {
    normalize_path_key(a) == normalize_path_key(b)
}

fn normalize_path_key(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let unified = raw.replace('/', "\\");
    // Strip Windows verbatim (`\\?\`) or verbatim UNC (`\\?\UNC\`) prefixes emitted by `fs::canonicalize`.
    let without_prefix = if let Some(unc) = unified.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = unified.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        unified
    };

    // Fold case only on Windows; preserve case sensitivity on Unix targets (e.g., Linux/WSL ext4).
    if cfg!(windows) {
        without_prefix.to_lowercase()
    } else {
        without_prefix
    }
}

/// Translates domain [`DecodeLimits`] into the underlying `image::Limits`.
///
/// Starts from `Limits::no_limits()` and explicitly sets each active bound so every limit is visible in one place.
fn to_image_limits(limits: &DecodeLimits) -> Limits {
    let mut out = Limits::no_limits();
    out.max_image_width = Some(limits.max_width);
    out.max_image_height = Some(limits.max_height);
    out.max_alloc = Some(limits.max_alloc_bytes);
    out
}

/// Checks whether the sniffed `image::ImageFormat` is within the supported allowlist (`JPEG`, `PNG`, `WebP`).
fn map_supported_image_format(fmt: ImageFormat, path: &Path) -> Result<Format, ImageError> {
    match fmt {
        ImageFormat::Jpeg => Ok(Format::Jpeg),
        ImageFormat::Png => Ok(Format::Png),
        ImageFormat::WebP => Ok(Format::Webp),
        other => Err(ImageError::decode_or_format(
            Some(path.to_path_buf()),
            DecodeOrFormatKind::UnsupportedContentFormat {
                format_name: format!("{other:?}"),
            },
        )),
    }
}

/// Safely decodes an image file using content magic-byte sniffing and layered decompression-bomb limits,
/// returning an owned [`Image`] normalized to `Rgb8` or `Rgba8` along with the detected [`Format`].
pub fn decode_image_with_limits(
    input_path: &Path,
    limits: &DecodeLimits,
) -> Result<(Image, Format), ImageError> {
    let meta = fs::metadata(input_path).map_err(|e| {
        ImageError::input_io(
            input_path,
            InputIoKind::OpenOrStatFailed {
                reason: e.to_string(),
            },
        )
    })?;

    if meta.is_dir() {
        return Err(ImageError::input_io(input_path, InputIoKind::IsDirectory));
    }

    if !meta.is_file() {
        return Err(ImageError::input_io(
            input_path,
            InputIoKind::NotRegularFile,
        ));
    }

    let file = File::open(input_path).map_err(|e| {
        ImageError::input_io(
            input_path,
            InputIoKind::OpenOrStatFailed {
                reason: e.to_string(),
            },
        )
    })?;

    let mut reader = ImageReader::new(BufReader::new(file))
        .with_guessed_format()
        .map_err(|e| {
            ImageError::input_io(
                input_path,
                InputIoKind::OpenOrStatFailed {
                    reason: e.to_string(),
                },
            )
        })?;

    // Enforce content-based format detection and our explicit format allowlist.
    let detected = reader.format().ok_or_else(|| {
        ImageError::decode_or_format(
            Some(input_path.to_path_buf()),
            DecodeOrFormatKind::UnrecognizedContent,
        )
    })?;

    let domain_format = map_supported_image_format(detected, input_path)?;

    // Attach decoder limits and parse only the header before allocating full pixel buffers.
    let img_limits = to_image_limits(limits);
    reader.limits(img_limits.clone());

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| map_decode_error(e, input_path))?;

    decoder
        .set_limits(img_limits)
        .map_err(|e| map_decode_error(e, input_path))?;

    let (w, h) = decoder.dimensions();
    let header_dims = Dimensions::new(w, h).map_err(|_| {
        ImageError::decode_or_format(
            Some(input_path.to_path_buf()),
            DecodeOrFormatKind::InvalidHeaderDimensions {
                width: w,
                height: h,
            },
        )
    })?;
    limits.validate_dimensions(header_dims)?;
    if decoder.total_bytes() > limits.max_alloc_bytes {
        return Err(ImageError::processing_or_limit(
            ProcessingOrLimitKind::AllocExceedsLimit {
                required_bytes: decoder.total_bytes(),
                max_bytes: limits.max_alloc_bytes,
            },
        ));
    }

    let dyn_img =
        DynamicImage::from_decoder(decoder).map_err(|e| map_decode_error(e, input_path))?;

    let actual_dims = Dimensions::new(dyn_img.width(), dyn_img.height()).map_err(|_| {
        ImageError::decode_or_format(
            Some(input_path.to_path_buf()),
            DecodeOrFormatKind::InvalidHeaderDimensions {
                width: dyn_img.width(),
                height: dyn_img.height(),
            },
        )
    })?;
    limits.validate_dimensions(actual_dims)?;

    let (pixel_format, raw_pixels) = match dyn_img {
        DynamicImage::ImageRgb8(buf) => (PixelFormat::Rgb8, buf.into_raw()),
        DynamicImage::ImageRgba8(buf) => (PixelFormat::Rgba8, buf.into_raw()),
        other if other.color().has_alpha() => (PixelFormat::Rgba8, other.into_rgba8().into_raw()),
        other => (PixelFormat::Rgb8, other.into_rgb8().into_raw()),
    };

    let image = Image::from_raw(actual_dims, pixel_format, raw_pixels)?;
    Ok((image, domain_format))
}

/// Encodes an [`Image`] into a same-directory temporary file and commits it according to [`OutputPolicy`].
///
/// Returns `Ok(true)` if an `Rgba8` image had its alpha channel stripped for JPEG output,
/// and `Ok(false)` otherwise. Callers are still expected to invoke [`validate_output_target`]
/// beforehand to enforce same-path input/output protection. This function does not guarantee
/// power-loss durability (`fsync`) or defend against hostile concurrent directory mutations.
pub fn encode_and_write_image(
    img: &Image,
    output_path: &Path,
    format: Format,
    metadata_policy: MetadataPolicy,
    policy: OutputPolicy,
) -> Result<bool, ImageError> {
    match metadata_policy {
        MetadataPolicy::StripAll => {}
    }

    let (parent_dir, _) = split_validated_output_parent_and_name(output_path)?;

    // Only RGBA8 -> JPEG requires allocating a new RGB8 buffer; all other combinations borrow zero-copy.
    let (encode_bytes, color_type, alpha_stripped): (Cow<'_, [u8]>, ExtendedColorType, bool) =
        match (format, img.format()) {
            (Format::Jpeg, PixelFormat::Rgba8) => (
                Cow::Owned(strip_alpha_to_rgb(img.as_bytes())),
                ExtendedColorType::Rgb8,
                true,
            ),
            (Format::Jpeg, PixelFormat::Rgb8) => (
                Cow::Borrowed(img.as_bytes()),
                ExtendedColorType::Rgb8,
                false,
            ),
            (Format::Png | Format::Webp, PixelFormat::Rgba8) => (
                Cow::Borrowed(img.as_bytes()),
                ExtendedColorType::Rgba8,
                false,
            ),
            (Format::Png | Format::Webp, PixelFormat::Rgb8) => (
                Cow::Borrowed(img.as_bytes()),
                ExtendedColorType::Rgb8,
                false,
            ),
        };

    // Create the staging file in the target's parent directory so final commit stays on the same filesystem.
    let temp_file = NamedTempFile::new_in(parent_dir).map_err(|e| {
        ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::WriteOrPersistFailed {
                reason: e.to_string(),
            },
        )
    })?;

    let mut writer = BufWriter::new(temp_file);
    let width = img.dimensions().width();
    let height = img.dimensions().height();

    let encode_result = match format {
        Format::Jpeg => JpegEncoder::new_with_quality(&mut writer, JPEG_DEFAULT_QUALITY)
            .write_image(encode_bytes.as_ref(), width, height, color_type),
        Format::Png => PngEncoder::new(&mut writer).write_image(
            encode_bytes.as_ref(),
            width,
            height,
            color_type,
        ),
        Format::Webp => WebPEncoder::new_lossless(&mut writer).write_image(
            encode_bytes.as_ref(),
            width,
            height,
            color_type,
        ),
    };

    encode_result.map_err(|e| map_encode_error(e, output_path))?;

    writer.flush().map_err(|e| {
        ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::WriteOrPersistFailed {
                reason: e.to_string(),
            },
        )
    })?;

    let temp_file = writer.into_inner().map_err(|e| {
        ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::WriteOrPersistFailed {
                reason: e.into_error().to_string(),
            },
        )
    })?;

    let persist_result = if policy.overwrite {
        temp_file.persist(output_path)
    } else {
        temp_file.persist_noclobber(output_path)
    };

    persist_result.map_err(|e| {
        let kind = if !policy.overwrite && e.error.kind() == ErrorKind::AlreadyExists {
            OutputSafetyKind::TargetAlreadyExists
        } else {
            OutputSafetyKind::WriteOrPersistFailed {
                reason: e.error.to_string(),
            }
        };

        ImageError::output_safety_or_io(output_path, kind)
    })?;

    Ok(alpha_stripped)
}

/// Drops the alpha channel from packed RGBA8 pixel bytes, producing tightly packed RGB8 bytes.
///
/// Precondition: input comes from a validated `Rgba8` [`Image`] whose byte length is a multiple of 4.
/// Performs direct channel stripping without background compositing.
fn strip_alpha_to_rgb(rgba_bytes: &[u8]) -> Vec<u8> {
    let pixel_count = rgba_bytes.len() / 4;
    let mut rgb = Vec::with_capacity(pixel_count * 3);

    for pixel in rgba_bytes.chunks_exact(4) {
        rgb.extend_from_slice(&pixel[..3]);
    }
    rgb
}

/// Anti-corruption mapper translating all `image::ImageError` variants into domain [`ImageError`].
fn map_decode_error(err: ExternalImageError, path: &Path) -> ImageError {
    match err {
        ExternalImageError::Limits(limit_err) => {
            let kind = match limit_err.kind() {
                LimitErrorKind::DimensionError => DecoderLimitKind::Dimension,
                LimitErrorKind::InsufficientMemory => DecoderLimitKind::InsufficientMemory,
                LimitErrorKind::Unsupported { .. } => DecoderLimitKind::Unsupported,
                _ => DecoderLimitKind::Other,
            };
            ImageError::processing_or_limit(ProcessingOrLimitKind::DecoderLimit {
                kind,
                detail: limit_err.to_string(),
            })
        }
        ExternalImageError::IoError(io_err) => ImageError::input_io(
            path,
            InputIoKind::OpenOrStatFailed {
                reason: io_err.to_string(),
            },
        ),
        ExternalImageError::Unsupported(unsup_err) => match unsup_err.kind() {
            UnsupportedErrorKind::Format(hint) => ImageError::decode_or_format(
                Some(path.to_path_buf()),
                DecodeOrFormatKind::UnsupportedContentFormat {
                    format_name: format!("{hint:?}"),
                },
            ),
            _ => ImageError::decode_or_format(
                Some(path.to_path_buf()),
                DecodeOrFormatKind::UnsupportedFeature {
                    detail: unsup_err.to_string(),
                },
            ),
        },
        ExternalImageError::Decoding(dec_err) => ImageError::decode_or_format(
            Some(path.to_path_buf()),
            DecodeOrFormatKind::DecodingFailed {
                detail: dec_err.to_string(),
            },
        ),
        ExternalImageError::Encoding(enc_err) => ImageError::decode_or_format(
            Some(path.to_path_buf()),
            DecodeOrFormatKind::EncodingFailed {
                detail: enc_err.to_string(),
            },
        ),
        ExternalImageError::Parameter(param_err) => ImageError::decode_or_format(
            Some(path.to_path_buf()),
            DecodeOrFormatKind::DecodingFailed {
                detail: param_err.to_string(),
            },
        ),
    }
}

/// Translates encoding-stage `image::ImageError` values into domain [`ImageError`].
fn map_encode_error(err: ExternalImageError, output_path: &Path) -> ImageError {
    match err {
        ExternalImageError::IoError(io_err) => ImageError::output_safety_or_io(
            output_path,
            OutputSafetyKind::WriteOrPersistFailed {
                reason: io_err.to_string(),
            },
        ),
        other => ImageError::decode_or_format(
            Some(output_path.to_path_buf()),
            DecodeOrFormatKind::EncodingFailed {
                detail: other.to_string(),
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use image::ColorType;

    use super::*;
    use crate::error::InvalidParamKind;
    use crate::model::{ResizeFilter, ResizeMode};

    /// Convenience helper for constructing non-zero test dimensions.
    fn nz(v: u32) -> NonZeroU32 {
        NonZeroU32::new(v).expect("test dimension must be non-zero")
    }

    /// Writes a synthetic RGB8 or RGBA8 PNG image to `path`.
    fn write_sample_png(path: &Path, width: u32, height: u32, rgba: bool) {
        let mut buf = Vec::new();
        if rgba {
            let pixels: Vec<u8> = (0..width * height)
                .flat_map(|i| [(i % 255) as u8, 120, 200, 180])
                .collect();
            PngEncoder::new(&mut buf)
                .write_image(&pixels, width, height, ExtendedColorType::Rgba8)
                .expect("encoding synthetic RGBA PNG should succeed");
        } else {
            let pixels: Vec<u8> = (0..width * height)
                .flat_map(|i| [(i % 255) as u8, 90, 160])
                .collect();
            PngEncoder::new(&mut buf)
                .write_image(&pixels, width, height, ExtendedColorType::Rgb8)
                .expect("encoding synthetic RGB PNG should succeed");
        }
        fs::write(path, buf).expect("writing synthetic PNG fixture should succeed");
    }

    /// Writes a synthetic RGB8 JPEG image to `path`.
    fn write_sample_jpeg(path: &Path, width: u32, height: u32) {
        let pixels: Vec<u8> = (0..width * height)
            .flat_map(|i| [(i % 255) as u8, 80, 140])
            .collect();
        let mut buf = Vec::new();
        JpegEncoder::new_with_quality(&mut buf, 90)
            .write_image(&pixels, width, height, ExtendedColorType::Rgb8)
            .expect("encoding synthetic JPEG should succeed");
        fs::write(path, buf).expect("writing synthetic JPEG fixture should succeed");
    }

    /// Builds a valid PNG with a standard `tEXt` metadata chunk inserted right before `IEND`.
    fn build_png_with_text_chunk(width: u32, height: u32, keyword: &[u8], text: &[u8]) -> Vec<u8> {
        let mut raw_png = Vec::new();
        let pixels: Vec<u8> = vec![42, 128, 210]
            .into_iter()
            .cycle()
            .take((width * height * 3) as usize)
            .collect();
        PngEncoder::new(&mut raw_png)
            .write_image(&pixels, width, height, ExtendedColorType::Rgb8)
            .expect("encoding base PNG should succeed");

        // A valid PNG ends with a fixed 12-byte IEND chunk (4B length 0 + 4B "IEND" + 4B CRC32).
        let iend_offset = raw_png.len() - 12;
        let mut with_text = Vec::with_capacity(raw_png.len() + keyword.len() + text.len() + 13);
        with_text.extend_from_slice(&raw_png[..iend_offset]);

        // PNG tEXt layout: keyword + single NUL separator + text payload.
        let mut chunk_data = Vec::with_capacity(keyword.len() + 1 + text.len());
        chunk_data.extend_from_slice(keyword);
        chunk_data.push(0);
        chunk_data.extend_from_slice(text);
        append_png_chunk(&mut with_text, *b"tEXt", &chunk_data);
        with_text.extend_from_slice(&raw_png[iend_offset..]);
        with_text
    }

    /// Builds a tiny (~65-byte) PNG declaring oversized IHDR dimensions to test decompression-bomb limits
    /// without allocating large pixel buffers in tests.
    ///
    /// `color_type` follows the PNG spec: `2` = RGB8 (3 B/px), `6` = RGBA8 (4 B/px).
    fn build_minimal_png_header_bytes(width: u32, height: u32, color_type: u8) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

        // IHDR payload is fixed 13 bytes: width(4B) + height(4B) + bit_depth(1B) + color_type(1B) + 3 flags.
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.push(8); // 8-bit depth
        ihdr.push(color_type);
        ihdr.push(0); // deflate compression
        ihdr.push(0); // default filter method
        ihdr.push(0); // non-interlaced
        append_png_chunk(&mut out, *b"IHDR", &ihdr);
        // Minimal valid empty zlib stream so header parsing completes and reaches limit checks.
        append_png_chunk(
            &mut out,
            *b"IDAT",
            &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
        );
        append_png_chunk(&mut out, *b"IEND", &[]);
        out
    }

    /// Appends a PNG chunk: big-endian length + 4-byte chunk type + payload + big-endian CRC32.
    fn append_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
        let len = u32::try_from(data.len()).expect("test chunk payload should fit in u32");
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&chunk_type);
        out.extend_from_slice(data);

        // Per the PNG spec, CRC32 covers chunk type + payload (excluding the length field).
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(&chunk_type);
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32_ieee(&crc_input).to_be_bytes());
    }

    /// Minimal pure-Rust IEEE 802.3 CRC32 (polynomial `0xEDB88320`) to avoid extra test dependencies.
    fn crc32_ieee(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    /// CT-01: Verifies fail-fast ordering in `resize_file` — invalid resize options (exit code 2)
    /// must fail before format inference and disk I/O (exit code 1), and format inference before disk I/O.
    #[test]
    fn resize_file_fail_fast_prioritizes_invalid_params_then_output_format() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let missing_in = dir.path().join("does_not_exist.png");
        let bad_ext_out = dir.path().join("output.bmp");

        let err_param = resize_file(
            &missing_in,
            &bad_ext_out,
            &ResizeOptions::default(),
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect_err("invalid ResizeOptions must fail first");
        assert_eq!(
            err_param,
            ImageError::InvalidParam(InvalidParamKind::FitMissingBothDimensions)
        );
        assert_eq!(err_param.suggested_exit_code(), 2);

        let valid_opts = ResizeOptions {
            width: Some(nz(64)),
            ..Default::default()
        };
        let err_fmt = resize_file(
            &missing_in,
            &bad_ext_out,
            &valid_opts,
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect_err("unsupported output extension must fail before disk I/O");
        assert_eq!(
            err_fmt,
            ImageError::DecodeOrFormat {
                path: Some(bad_ext_out),
                kind: DecodeOrFormatKind::UnsupportedExtension {
                    ext: "bmp".to_string(),
                },
            }
        );
        assert_eq!(err_fmt.suggested_exit_code(), 1);
    }

    /// CT-02: Verifies case-insensitive output extension inference and path attachment on error.
    #[test]
    fn infer_output_format_accepts_supported_and_attaches_path_on_error() {
        assert_eq!(
            infer_output_format(Path::new("a.jpg")).unwrap(),
            Format::Jpeg
        );
        assert_eq!(
            infer_output_format(Path::new("dir/B.JPEG")).unwrap(),
            Format::Jpeg
        );
        assert_eq!(
            infer_output_format(Path::new("c.Png")).unwrap(),
            Format::Png
        );
        assert_eq!(
            infer_output_format(Path::new("d.WEBP")).unwrap(),
            Format::Webp
        );

        let missing_ext = Path::new("no_extension");
        assert_eq!(
            infer_output_format(missing_ext),
            Err(ImageError::DecodeOrFormat {
                path: Some(missing_ext.to_path_buf()),
                kind: DecodeOrFormatKind::MissingExtension,
            })
        );

        let unsupported_ext = Path::new("out.bmp");
        assert_eq!(
            infer_output_format(unsupported_ext),
            Err(ImageError::DecodeOrFormat {
                path: Some(unsupported_ext.to_path_buf()),
                kind: DecodeOrFormatKind::UnsupportedExtension {
                    ext: "bmp".to_string(),
                },
            })
        );
    }

    /// CT-03: End-to-end cross-format conversions (PNG / lossless WebP / JPEG), lossless roundtrip verification,
    /// and structured `ResizeSummary` reporting.
    #[test]
    fn cross_format_lossless_roundtrip_and_resize_file_e2e() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let in_png = dir.path().join("in_rgba.png");
        let out_webp = dir.path().join("out_lossless.webp");
        let out_png = dir.path().join("back_from_webp.png");
        let out_jpg = dir.path().join("from_webp.jpg");
        let out_from_jpg_webp = dir.path().join("from_jpg.webp");

        // Build a solid 8x4 RGBA PNG so lossless WebP roundtrip pixels can be compared byte-for-byte.
        let solid = [30_u8, 140, 210, 255];
        let mut png_bytes = Vec::new();
        let raw_pixels: Vec<u8> = solid.iter().copied().cycle().take(8 * 4 * 4).collect();
        PngEncoder::new(&mut png_bytes)
            .write_image(&raw_pixels, 8, 4, ExtendedColorType::Rgba8)
            .unwrap();
        fs::write(&in_png, png_bytes).unwrap();

        let limits = DecodeLimits::default();

        // 1. PNG -> lossless WebP (fit width=4, Fast)
        let s1 = resize_file(
            &in_png,
            &out_webp,
            &ResizeOptions {
                width: Some(nz(4)),
                filter: ResizeFilter::Fast,
                ..Default::default()
            },
            &limits,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect("PNG -> WebP resize should succeed");
        assert_eq!(s1.input_dimensions, Dimensions::new(8, 4).unwrap());
        assert_eq!(s1.output_dimensions, Dimensions::new(4, 2).unwrap());
        assert_eq!(s1.input_format, Format::Png);
        assert_eq!(s1.output_format, Format::Webp);
        assert_eq!(s1.metadata_policy, MetadataPolicy::StripAll);
        assert!(!s1.alpha_stripped);

        // 2. WebP -> PNG (passthrough dimensions, verify lossless pixel preservation)
        let s2 = resize_file(
            &out_webp,
            &out_png,
            &ResizeOptions {
                width: Some(nz(4)),
                ..Default::default()
            },
            &limits,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect("WebP -> PNG passthrough conversion should succeed");
        assert_eq!(s2.input_format, Format::Webp);
        assert_eq!(s2.output_format, Format::Png);
        assert!(!s2.alpha_stripped);

        let (decoded_back, fmt_back) = decode_image_with_limits(&out_png, &limits).unwrap();
        assert_eq!(fmt_back, Format::Png);
        assert_eq!(decoded_back.dimensions(), Dimensions::new(4, 2).unwrap());
        assert_eq!(decoded_back.format(), PixelFormat::Rgba8);
        assert!(
            decoded_back
                .as_bytes()
                .chunks_exact(4)
                .all(|px| px == solid),
            "lossless WebP -> PNG roundtrip must preserve pixel values exactly"
        );

        // 3. WebP (RGBA8) -> JPEG (Exact 3x3, must report alpha_stripped = true)
        let s3 = resize_file(
            &out_webp,
            &out_jpg,
            &ResizeOptions {
                width: Some(nz(3)),
                height: Some(nz(3)),
                mode: ResizeMode::Exact,
                ..Default::default()
            },
            &limits,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect("WebP(RGBA8) -> JPEG conversion should succeed");
        assert_eq!(s3.output_dimensions, Dimensions::new(3, 3).unwrap());
        assert_eq!(s3.input_format, Format::Webp);
        assert_eq!(s3.output_format, Format::Jpeg);
        assert!(s3.alpha_stripped);

        // 4. JPEG -> WebP (allow_upscale = true, Balanced)
        let s4 = resize_file(
            &out_jpg,
            &out_from_jpg_webp,
            &ResizeOptions {
                width: Some(nz(6)),
                allow_upscale: true,
                filter: ResizeFilter::Balanced,
                ..Default::default()
            },
            &limits,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect("JPEG -> WebP upscale conversion should succeed");
        assert_eq!(s4.input_format, Format::Jpeg);
        assert_eq!(s4.output_format, Format::Webp);
        assert_eq!(s4.output_dimensions, Dimensions::new(6, 6).unwrap());
        assert!(!s4.alpha_stripped);
    }

    /// CT-04: Verifies magic-byte sniffing overrides mismatched extensions, allowlist rejects GIF,
    /// and L8/La8 images normalize to Rgb8/Rgba8.
    #[test]
    fn magic_bytes_sniffing_decodes_disguised_extension_and_normalizes_l8_la8() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let limits = DecodeLimits::default();

        // 1. Real PNG disguised with `.jpg` extension must be sniffed as Format::Png.
        let disguised = dir.path().join("actually_png.jpg");
        write_sample_png(&disguised, 6, 4, false);
        let (img, fmt) = decode_image_with_limits(&disguised, &limits).unwrap();
        assert_eq!(fmt, Format::Png, "magic-byte sniffing must detect real PNG");
        assert_eq!(img.dimensions(), Dimensions::new(6, 4).unwrap());
        assert_eq!(img.format(), PixelFormat::Rgb8);

        // 2. Known format outside the allowlist (GIF) must be rejected before creating a decoder.
        let gif_file = dir.path().join("disguised_gif.png");
        fs::write(&gif_file, b"GIF89a\x01\x00\x01\x00\x00\x00\x00;").unwrap();
        assert_eq!(
            decode_image_with_limits(&gif_file, &limits),
            Err(ImageError::DecodeOrFormat {
                path: Some(gif_file),
                kind: DecodeOrFormatKind::UnsupportedContentFormat {
                    format_name: "Gif".to_string(),
                },
            })
        );

        // 3. Grayscale without alpha (L8) normalizes to Rgb8.
        let l8_path = dir.path().join("gray.png");
        let mut l8_buf = Vec::new();
        PngEncoder::new(&mut l8_buf)
            .write_image(&[100, 150, 200, 250], 2, 2, ColorType::L8.into())
            .unwrap();
        fs::write(&l8_path, l8_buf).unwrap();
        let (l8_img, _) = decode_image_with_limits(&l8_path, &limits).unwrap();
        assert_eq!(l8_img.format(), PixelFormat::Rgb8);

        // 4. Grayscale with alpha (La8) normalizes to Rgba8.
        let la8_path = dir.path().join("gray_alpha.png");
        let mut la8_buf = Vec::new();
        PngEncoder::new(&mut la8_buf)
            .write_image(
                &[100, 50, 150, 60, 200, 70, 250, 80],
                2,
                2,
                ColorType::La8.into(),
            )
            .unwrap();
        fs::write(&la8_path, la8_buf).unwrap();
        let (la8_img, _) = decode_image_with_limits(&la8_path, &limits).unwrap();
        assert_eq!(la8_img.format(), PixelFormat::Rgba8);
    }

    /// CT-05: Verifies RGBA8 -> JPEG reports `alpha_stripped = true` while RGB8 -> JPEG reports `false`.
    #[test]
    fn rgba_to_jpeg_sets_alpha_stripped_and_rgb_to_jpeg_does_not() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let rgba_img = Image::from_rgba_pixels(4, 4, vec![120_u8; 4 * 4 * 4]).unwrap();
        let rgb_img = Image::from_rgb_pixels(4, 4, vec![120_u8; 4 * 4 * 3]).unwrap();

        let jpg_from_rgba = dir.path().join("from_rgba.jpg");
        let stripped = encode_and_write_image(
            &rgba_img,
            &jpg_from_rgba,
            Format::Jpeg,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .unwrap();
        assert!(stripped, "Rgba8 -> JPEG must return alpha_stripped = true");

        let jpg_from_rgb = dir.path().join("from_rgb.jpg");
        let not_stripped = encode_and_write_image(
            &rgb_img,
            &jpg_from_rgb,
            Format::Jpeg,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .unwrap();
        assert!(
            !not_stripped,
            "Rgb8 -> JPEG must return alpha_stripped = false"
        );

        let (decoded, fmt) =
            decode_image_with_limits(&jpg_from_rgba, &DecodeLimits::default()).unwrap();
        assert_eq!(fmt, Format::Jpeg);
        assert_eq!(decoded.format(), PixelFormat::Rgb8);
    }

    /// CT-06: Verifies `MetadataPolicy::StripAll` removes PNG `tEXt` metadata chunks on re-encode.
    #[test]
    fn metadata_policy_strip_all_removes_png_text_chunks() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let in_png = dir.path().join("with_text.png");
        let out_png = dir.path().join("stripped.png");

        let secret = b"SECRET_GPS_LAT_39_9042_LON_116_4074";
        let png_bytes = build_png_with_text_chunk(8, 8, b"Comment", secret);
        assert!(png_bytes.windows(4).any(|w| w == b"tEXt"));
        assert!(png_bytes.windows(secret.len()).any(|w| w == secret));
        fs::write(&in_png, png_bytes).unwrap();

        resize_file(
            &in_png,
            &out_png,
            &ResizeOptions {
                width: Some(nz(4)),
                ..Default::default()
            },
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect("resizing PNG with tEXt chunk should succeed");

        let out_bytes = fs::read(&out_png).unwrap();
        assert!(
            !out_bytes.windows(4).any(|w| w == b"tEXt"),
            "StripAll output must not retain PNG tEXt chunks"
        );
        assert!(
            !out_bytes.windows(secret.len()).any(|w| w == secret),
            "StripAll output must not retain source metadata text"
        );
    }

    /// CT-07: Verifies same-path rejection (identical, relative `..`, and Windows case-folded paths)
    /// even when `overwrite = true`, without altering the original input bytes.
    #[test]
    fn same_path_detection_blocks_relative_and_windows_case_even_with_overwrite() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let sub = dir.path().join("sub");
        fs::create_dir_all(&sub).unwrap();

        let in_png = dir.path().join("in.png");
        write_sample_png(&in_png, 4, 4, false);
        let original_bytes = fs::read(&in_png).unwrap();

        let relative_equiv = sub.join("..").join("in.png");

        for policy in [
            OutputPolicy { overwrite: false },
            OutputPolicy { overwrite: true },
        ] {
            for candidate in [&in_png, &relative_equiv] {
                assert_eq!(
                    validate_output_target(&in_png, candidate, policy),
                    Err(ImageError::OutputSafetyOrIo {
                        path: candidate.clone(),
                        kind: OutputSafetyKind::SameInputOutputPath,
                    })
                );
            }
        }

        // Case-insensitive same-path check applies only on Windows so Linux/WSL test runs stay accurate.
        if cfg!(windows) {
            let upper_case = dir.path().join("IN.PNG");
            for policy in [
                OutputPolicy { overwrite: false },
                OutputPolicy { overwrite: true },
            ] {
                assert_eq!(
                    validate_output_target(&in_png, &upper_case, policy),
                    Err(ImageError::OutputSafetyOrIo {
                        path: upper_case.clone(),
                        kind: OutputSafetyKind::SameInputOutputPath,
                    })
                );
            }

            let err = resize_file(
                &in_png,
                &upper_case,
                &ResizeOptions {
                    width: Some(nz(2)),
                    ..Default::default()
                },
                &DecodeLimits::default(),
                MetadataPolicy::StripAll,
                OutputPolicy { overwrite: true },
            )
            .expect_err("Windows in.png vs IN.PNG must be rejected even with overwrite=true");
            assert_eq!(
                err,
                ImageError::OutputSafetyOrIo {
                    path: upper_case,
                    kind: OutputSafetyKind::SameInputOutputPath,
                }
            );
        }

        assert_eq!(fs::read(&in_png).unwrap(), original_bytes);
    }

    /// CT-08: Verifies default overwrite protection, explicit overwrite replacement, and direct
    /// `persist_noclobber` enforcement in `encode_and_write_image` without leaving temp files behind.
    #[test]
    fn overwrite_policy_protects_existing_file_and_persist_noclobber_enforces_it() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let in_png = dir.path().join("in.png");
        let out_png = dir.path().join("out.png");
        write_sample_png(&in_png, 8, 8, false);
        fs::write(&out_png, b"EXISTING_SENTINEL").unwrap();

        let opts = ResizeOptions {
            width: Some(nz(4)),
            ..Default::default()
        };

        // 1. Through `resize_file`: default policy rejects overwriting and leaves sentinel intact.
        let err = resize_file(
            &in_png,
            &out_png,
            &opts,
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy { overwrite: false },
        )
        .expect_err("existing output must not be overwritten without overwrite=true");
        assert_eq!(
            err,
            ImageError::OutputSafetyOrIo {
                path: out_png.clone(),
                kind: OutputSafetyKind::TargetAlreadyExists,
            }
        );
        assert_eq!(fs::read(&out_png).unwrap(), b"EXISTING_SENTINEL");

        // 2. Direct call to `encode_and_write_image` (bypassing preflight) must still be blocked
        //    at commit time by `persist_noclobber` and clean up its temp file.
        let sample_img = Image::from_rgb_pixels(2, 2, vec![10_u8; 2 * 2 * 3]).unwrap();
        let direct_err = encode_and_write_image(
            &sample_img,
            &out_png,
            Format::Png,
            MetadataPolicy::StripAll,
            OutputPolicy { overwrite: false },
        )
        .expect_err("persist_noclobber must independently block overwriting an existing target");
        assert_eq!(
            direct_err,
            ImageError::OutputSafetyOrIo {
                path: out_png.clone(),
                kind: OutputSafetyKind::TargetAlreadyExists,
            }
        );
        assert_eq!(fs::read(&out_png).unwrap(), b"EXISTING_SENTINEL");
        assert_eq!(
            fs::read_dir(dir.path()).unwrap().count(),
            2,
            "failed persist_noclobber must not leave any temporary files behind"
        );

        // 3. Explicit overwrite=true on a distinct target replaces the file cleanly.
        let summary = resize_file(
            &in_png,
            &out_png,
            &opts,
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy { overwrite: true },
        )
        .expect("explicit overwrite=true should replace distinct target");
        assert_eq!(summary.output_dimensions, Dimensions::new(4, 4).unwrap());
        let (decoded, _) = decode_image_with_limits(&out_png, &DecodeLimits::default()).unwrap();
        assert_eq!(decoded.dimensions(), Dimensions::new(4, 4).unwrap());
    }

    /// CT-09: Verifies missing parent directories are not auto-created, and rejects trailing separators,
    /// file-as-parent paths, and existing directory targets.
    #[test]
    fn missing_parent_dir_and_invalid_output_paths_are_rejected() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let in_png = dir.path().join("in.png");
        write_sample_png(&in_png, 4, 4, false);

        // 1. Missing parent directory must error without silently creating it.
        let missing_dir = dir.path().join("nonexistent_parent");
        let out_in_missing = missing_dir.join("out.png");
        let err_missing = resize_file(
            &in_png,
            &out_in_missing,
            &ResizeOptions {
                width: Some(nz(2)),
                ..Default::default()
            },
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect_err("missing parent directory must be rejected");
        assert!(matches!(
            err_missing,
            ImageError::OutputSafetyOrIo {
                path,
                kind: OutputSafetyKind::ParentDirMissingOrInaccessible { parent, .. },
            } if path == out_in_missing && parent == missing_dir
        ));
        assert!(
            !missing_dir.exists(),
            "missing output parent directory must not be auto-created"
        );

        // 2. Trailing path separator must be rejected as TrailingPathSeparator.
        let trailing_str = format!("{}/", dir.path().display());
        let trailing_path = Path::new(&trailing_str);
        assert_eq!(
            validate_output_target(&in_png, trailing_path, OutputPolicy::default()),
            Err(ImageError::OutputSafetyOrIo {
                path: trailing_path.to_path_buf(),
                kind: OutputSafetyKind::TrailingPathSeparator,
            })
        );

        // 3. Regular file used as parent directory must be rejected as ParentNotDirectory.
        let file_as_parent = dir.path().join("not_a_dir");
        fs::write(&file_as_parent, b"regular file").unwrap();
        let under_file = file_as_parent.join("out.png");
        assert_eq!(
            validate_output_target(&in_png, &under_file, OutputPolicy::default()),
            Err(ImageError::OutputSafetyOrIo {
                path: under_file,
                kind: OutputSafetyKind::ParentNotDirectory {
                    parent: file_as_parent,
                },
            })
        );

        // 4. Existing directory passed as output path must be rejected as TargetIsDirectory.
        let existing_dir = dir.path().join("existing_folder");
        fs::create_dir(&existing_dir).unwrap();
        assert_eq!(
            validate_output_target(&in_png, &existing_dir, OutputPolicy::default()),
            Err(ImageError::OutputSafetyOrIo {
                path: existing_dir,
                kind: OutputSafetyKind::TargetIsDirectory,
            })
        );
    }

    /// CT-10: Verifies empty files, random garbage, and CRC-corrupted PNGs fail cleanly
    /// without panicking or leaving output/temporary files behind.
    #[test]
    fn corrupt_or_truncated_streams_fail_cleanly_without_leftover_files() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let limits = DecodeLimits::default();
        let opts = ResizeOptions {
            width: Some(nz(4)),
            ..Default::default()
        };

        // 1. Unrecognized magic bytes (empty and garbage inputs) -> UnrecognizedContent.
        for name in ["corrupt.png", "corrupt.jpg", "corrupt.webp", "empty.png"] {
            let bad_in = dir.path().join(name);
            let out_png = dir.path().join(format!("out_{name}.png"));
            if name == "empty.png" {
                fs::write(&bad_in, b"").unwrap();
            } else {
                fs::write(&bad_in, b"NOT_AN_IMAGE_CORRUPTED_BYTES_123456").unwrap();
            }

            let err = resize_file(
                &bad_in,
                &out_png,
                &opts,
                &limits,
                MetadataPolicy::StripAll,
                OutputPolicy::default(),
            )
            .expect_err("corrupt or empty input stream must fail");
            assert_eq!(
                err,
                ImageError::DecodeOrFormat {
                    path: Some(bad_in),
                    kind: DecodeOrFormatKind::UnrecognizedContent,
                }
            );
            assert!(
                !out_png.exists(),
                "failed resize must not produce an output file"
            );
        }

        // 2. Valid PNG signature with corrupted IHDR byte (breaks CRC) -> DecodingFailed.
        let broken_png = dir.path().join("broken_crc.png");
        let out_broken = dir.path().join("out_broken.png");
        write_sample_png(&broken_png, 4, 4, false);
        let mut bytes = fs::read(&broken_png).unwrap();
        bytes[16] ^= 0xFF; // Flip the first width byte inside IHDR to trigger deterministic CRC failure.
        fs::write(&broken_png, bytes).unwrap();

        let err_crc = resize_file(
            &broken_png,
            &out_broken,
            &opts,
            &limits,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect_err("CRC-corrupted PNG must fail decoding");
        assert!(matches!(
            err_crc,
            ImageError::DecodeOrFormat {
                path: Some(p),
                kind: DecodeOrFormatKind::DecodingFailed { .. },
            } if p == broken_png
        ));
        assert!(
            !out_broken.exists(),
            "decode failure must not produce an output file"
        );

        let entries: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            entries.len(),
            5,
            "failed runs must not leave temporary or partial files behind: {entries:?}"
        );
    }

    /// CT-11: Verifies all three decompression-bomb defenses (max edge > 16,384 px,
    /// max allocation budget, and max total pixels > 100M) trigger before large pixel allocation.
    #[test]
    fn decompression_bomb_headers_are_rejected_before_large_allocation() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let limits = DecodeLimits::default();

        // 1. Single edge > 16,384 px -> intercepted by `PngDecoder::with_limits` as DecoderLimit(Dimension).
        let wide_bomb = dir.path().join("wide_bomb.png");
        fs::write(&wide_bomb, build_minimal_png_header_bytes(20_000, 100, 6)).unwrap();
        let wide_err = decode_image_with_limits(&wide_bomb, &limits)
            .expect_err("20,000x100 PNG header must be rejected by max edge limit");
        assert!(matches!(
            wide_err,
            ImageError::ProcessingOrLimit(ProcessingOrLimitKind::DecoderLimit {
                kind: DecoderLimitKind::Dimension,
                ..
            })
        ));

        // 2. Allocation budget exceeded: 1,000x1,000 RGBA8 (1M px <= 100M, but 4,000,000 B > 2 MiB)
        //    passes dimension and total-pixel checks and hits the explicit `total_bytes > max_alloc_bytes` check.
        let alloc_bomb = dir.path().join("alloc_bomb.png");
        fs::write(&alloc_bomb, build_minimal_png_header_bytes(1_000, 1_000, 6)).unwrap();
        let tight_alloc_limits = DecodeLimits {
            max_alloc_bytes: 2 * 1024 * 1024,
            ..limits
        };
        let alloc_err = decode_image_with_limits(&alloc_bomb, &tight_alloc_limits)
            .expect_err("PNG header exceeding max_alloc_bytes must be rejected");
        assert_eq!(
            alloc_err,
            ImageError::ProcessingOrLimit(ProcessingOrLimitKind::AllocExceedsLimit {
                required_bytes: 4_000_000,
                max_bytes: 2 * 1024 * 1024,
            })
        );

        // 3. Total pixels > 100M while single edge <= 16,384 and RGB8 size (~346 MiB) < 512 MiB
        //    -> passes `image::Limits` and is caught by `DecodeLimits::validate_dimensions`.
        let pixel_bomb = dir.path().join("pixel_bomb.png");
        fs::write(
            &pixel_bomb,
            build_minimal_png_header_bytes(11_000, 11_000, 2),
        )
        .unwrap();
        let out_after_bomb = dir.path().join("should_not_exist.png");
        let pixel_err = resize_file(
            &pixel_bomb,
            &out_after_bomb,
            &ResizeOptions {
                width: Some(nz(64)),
                ..Default::default()
            },
            &limits,
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect_err("11,000x11,000 RGB8 (>100M pixels) must be rejected by total-pixel limit");
        assert_eq!(
            pixel_err,
            ImageError::ProcessingOrLimit(ProcessingOrLimitKind::TotalPixelsExceedLimit {
                width: 11_000,
                height: 11_000,
                actual: 121_000_000,
                max: 100_000_000,
            })
        );
        assert!(
            !out_after_bomb.exists(),
            "limit rejection must not create an output file"
        );
    }

    /// CT-12: Verifies non-ASCII Unicode paths containing spaces work end-to-end.
    #[test]
    fn unicode_and_spaces_in_paths_work_end_to_end() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        // Intentionally uses multi-byte non-ASCII Unicode characters and spaces to test path handling.
        let in_dir = dir.path().join("café unicode dir");
        let out_dir = dir.path().join("output résumé dir");
        fs::create_dir_all(&in_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let in_file = in_dir.join("naïve sample.jpg");
        let out_file = out_dir.join("resized élite.webp");
        write_sample_jpeg(&in_file, 16, 8);

        let summary = resize_file(
            &in_file,
            &out_file,
            &ResizeOptions {
                width: Some(nz(8)),
                ..Default::default()
            },
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect("Unicode paths with spaces should work end-to-end");
        assert_eq!(summary.input_dimensions, Dimensions::new(16, 8).unwrap());
        assert_eq!(summary.output_dimensions, Dimensions::new(8, 4).unwrap());
        assert_eq!(summary.input_format, Format::Jpeg);
        assert_eq!(summary.output_format, Format::Webp);

        let (decoded, fmt) = decode_image_with_limits(&out_file, &DecodeLimits::default()).unwrap();
        assert_eq!(fmt, Format::Webp);
        assert_eq!(decoded.dimensions(), Dimensions::new(8, 4).unwrap());
    }

    /// CT-13: Verifies missing input files and directory inputs map to exact `InputIoKind` variants.
    #[test]
    fn missing_or_directory_input_returns_typed_input_io() {
        let dir = tempfile::tempdir().expect("creating temp dir should succeed");
        let missing = dir.path().join("does_not_exist.png");
        let out = dir.path().join("out.png");

        let err_missing = resize_file(
            &missing,
            &out,
            &ResizeOptions {
                width: Some(nz(4)),
                ..Default::default()
            },
            &DecodeLimits::default(),
            MetadataPolicy::StripAll,
            OutputPolicy::default(),
        )
        .expect_err("missing input file must return InputIo::OpenOrStatFailed");
        assert!(matches!(
            err_missing,
            ImageError::InputIo {
                path,
                kind: InputIoKind::OpenOrStatFailed { .. },
            } if path == missing
        ));

        let sub_dir = dir.path().join("a_folder");
        fs::create_dir_all(&sub_dir).unwrap();
        assert_eq!(
            decode_image_with_limits(&sub_dir, &DecodeLimits::default()),
            Err(ImageError::InputIo {
                path: sub_dir,
                kind: InputIoKind::IsDirectory,
            })
        );
    }
}
