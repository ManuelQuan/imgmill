pub mod format;
pub use format::{DecodeLimits, Format, MetadataPolicy};

pub mod image;
pub use image::{Dimensions, Image, PixelFormat};

pub mod resize;
pub use resize::{ResizeFilter, ResizeMode, ResizeOptions, ResizeSummary};

pub mod output;
pub use output::OutputPolicy;

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use crate::error::{
        Axis, DecodeOrFormatKind, ImageError, InvalidParamKind, ProcessingOrLimitKind,
    };

    #[test]
    fn dimensions_rejects_zero_width_or_height() {
        assert_eq!(
            Dimensions::new(0, 100),
            Err(ImageError::InvalidParam(InvalidParamKind::ZeroDimension {
                axis: Axis::Width,
                width: 0,
                height: 100,
            }))
        );
        assert_eq!(
            Dimensions::new(100, 0),
            Err(ImageError::InvalidParam(InvalidParamKind::ZeroDimension {
                axis: Axis::Height,
                width: 100,
                height: 0,
            }))
        );
        assert_eq!(
            Dimensions::new(0, 0),
            Err(ImageError::InvalidParam(InvalidParamKind::ZeroDimension {
                axis: Axis::Width,
                width: 0,
                height: 0,
            }))
        );

        let d = Dimensions::new(1920, 1080).expect("non-zero dimensions should succeed");
        assert_eq!(d.width(), 1920);
        assert_eq!(d.height(), 1080);
        assert_eq!(d.width_nz().get(), 1920);
        assert_eq!(d.height_nz().get(), 1080);
        assert_eq!(d.total_pixels(), 1920 * 1080);
        assert_eq!(d.to_string(), "1920x1080");

        let from_nz = Dimensions::from_non_zero(d.width_nz(), d.height_nz());
        assert_eq!(from_nz, d);
    }

    #[test]
    fn pixel_format_properties() {
        assert_eq!(PixelFormat::Rgb8.bytes_per_pixel(), 3);
        assert!(!PixelFormat::Rgb8.has_alpha());
        assert_eq!(PixelFormat::Rgb8.label(), "Rgb8");
        assert_eq!(PixelFormat::Rgba8.bytes_per_pixel(), 4);
        assert!(PixelFormat::Rgba8.has_alpha());
        assert_eq!(PixelFormat::Rgba8.label(), "Rgba8");
    }

    #[test]
    fn image_from_raw_validates_exact_buffer_length() {
        let dims = Dimensions::new(2, 2).unwrap();

        let valid = Image::from_raw(dims, PixelFormat::Rgb8, vec![0_u8; 12])
            .expect("exact 12-byte Rgb8 buffer should succeed");
        assert_eq!(valid.dimensions(), dims);
        assert_eq!(valid.format(), PixelFormat::Rgb8);
        assert_eq!(valid.as_bytes().len(), 12);

        assert_eq!(
            Image::from_raw(dims, PixelFormat::Rgb8, vec![0_u8; 11]),
            Err(ImageError::InvalidParam(
                InvalidParamKind::BufferLengthMismatch {
                    width: 2,
                    height: 2,
                    format_name: "Rgb8",
                    expected: 12,
                    actual: 11,
                }
            ))
        );
        assert_eq!(
            Image::from_raw(dims, PixelFormat::Rgb8, vec![0_u8; 13]),
            Err(ImageError::InvalidParam(
                InvalidParamKind::BufferLengthMismatch {
                    width: 2,
                    height: 2,
                    format_name: "Rgb8",
                    expected: 12,
                    actual: 13,
                }
            ))
        );
    }

    #[test]
    fn image_from_raw_prevents_multiplication_overflow() {
        let huge = Dimensions::new(u32::MAX, u32::MAX).unwrap();
        assert_eq!(
            Image::expected_byte_len(huge, PixelFormat::Rgba8),
            Err(ImageError::InvalidParam(
                InvalidParamKind::BufferSizeOverflow {
                    width: u32::MAX,
                    height: u32::MAX,
                    bytes_per_pixel: 4,
                }
            ))
        );

        assert!(matches!(
            Image::from_raw(huge, PixelFormat::Rgba8, Vec::new()),
            Err(ImageError::InvalidParam(
                InvalidParamKind::BufferSizeOverflow { .. }
            ))
        ));
    }

    #[test]
    fn image_zero_copy_into_raw_and_rebuild_roundtrip() {
        let dims = Dimensions::new(2, 1).unwrap();
        let buffer = vec![10_u8, 20, 30, 255, 40, 50, 60, 128];
        let expected_bytes = buffer.clone();
        let expected_ptr = buffer.as_ptr();
        let expected_cap = buffer.capacity();

        let img = Image::from_rgba_pixels(2, 1, buffer).expect("Rgba8 construction should succeed");
        assert_eq!(img.as_bytes().as_ptr(), expected_ptr);

        let recovered = img.into_raw();
        assert_eq!(recovered.as_ptr(), expected_ptr);
        assert_eq!(recovered.capacity(), expected_cap);
        assert_eq!(recovered, expected_bytes);

        let rebuilt = Image::from_raw(dims, PixelFormat::Rgba8, recovered).unwrap();
        assert_eq!(rebuilt.as_bytes(), expected_bytes.as_slice());

        assert!(matches!(
            Image::from_rgb_pixels(0, 2, vec![]),
            Err(ImageError::InvalidParam(InvalidParamKind::ZeroDimension {
                axis: Axis::Width,
                ..
            }))
        ));
        let rgb = Image::from_rgb_pixels(1, 2, vec![1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(rgb.format(), PixelFormat::Rgb8);
    }

    #[test]
    fn resize_options_validate_mode_combinations() {
        let nz100 = NonZeroU32::new(100).unwrap();

        assert_eq!(
            ResizeOptions::default().validate(),
            Err(ImageError::InvalidParam(
                InvalidParamKind::FitMissingBothDimensions
            ))
        );

        assert!(
            ResizeOptions {
                width: Some(nz100),
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            ResizeOptions {
                height: Some(nz100),
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
        assert!(
            ResizeOptions {
                width: Some(nz100),
                height: Some(nz100),
                ..Default::default()
            }
            .validate()
            .is_ok()
        );

        for exact_bad in [
            ResizeOptions {
                mode: ResizeMode::Exact,
                ..Default::default()
            },
            ResizeOptions {
                width: Some(nz100),
                mode: ResizeMode::Exact,
                ..Default::default()
            },
            ResizeOptions {
                height: Some(nz100),
                mode: ResizeMode::Exact,
                ..Default::default()
            },
        ] {
            assert_eq!(
                exact_bad.validate(),
                Err(ImageError::InvalidParam(
                    InvalidParamKind::ExactMissingDimension
                ))
            );
        }

        assert!(
            ResizeOptions {
                width: Some(nz100),
                height: Some(nz100),
                mode: ResizeMode::Exact,
                ..Default::default()
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn defaults_match_contract() {
        let opts = ResizeOptions::default();
        assert_eq!(opts.mode, ResizeMode::Fit);
        assert!(!opts.allow_upscale);
        assert_eq!(opts.filter, ResizeFilter::High);
        assert!(opts.width.is_none());
        assert!(opts.height.is_none());

        assert_eq!(MetadataPolicy::default(), MetadataPolicy::StripAll);
        assert!(!OutputPolicy::default().overwrite);

        let limits = DecodeLimits::default();
        assert_eq!(limits.max_width, 16_384);
        assert_eq!(limits.max_height, 16_384);
        assert_eq!(limits.max_total_pixels, 100_000_000);
        assert_eq!(limits.max_alloc_bytes, 512 * 1024 * 1024);
    }

    #[test]
    fn format_from_extension_handles_case_dots_and_unsupported() {
        assert_eq!(Format::from_extension("jpg").unwrap(), Format::Jpeg);
        assert_eq!(Format::from_extension(".JPEG").unwrap(), Format::Jpeg);
        assert_eq!(Format::from_extension("PnG").unwrap(), Format::Png);
        assert_eq!(Format::from_extension(".webp").unwrap(), Format::Webp);

        assert_eq!(Format::Jpeg.canonical_extension(), "jpg");
        assert_eq!(Format::Png.canonical_extension(), "png");
        assert_eq!(Format::Webp.canonical_extension(), "webp");

        for empty in ["", "   ", "."] {
            assert_eq!(
                Format::from_extension(empty),
                Err(ImageError::DecodeOrFormat {
                    path: None,
                    kind: DecodeOrFormatKind::MissingExtension,
                })
            );
        }

        for bad in ["bmp", ".gif", "tiff", "avif"] {
            let err = Format::from_extension(bad).expect_err("unsupported extension should fail");
            assert!(matches!(
                err,
                ImageError::DecodeOrFormat {
                    path: None,
                    kind: DecodeOrFormatKind::UnsupportedExtension { .. },
                }
            ));
            assert_eq!(err.suggested_exit_code(), 1);
        }
    }

    #[test]
    fn decode_limits_validate_dimensions_catches_width_height_and_pixels() {
        let limits = DecodeLimits::default();
        assert!(
            limits
                .validate_dimensions(Dimensions::new(16_384, 6_000).unwrap())
                .is_ok()
        );

        assert_eq!(
            limits.validate_dimensions(Dimensions::new(16_385, 100).unwrap()),
            Err(ImageError::ProcessingOrLimit(
                ProcessingOrLimitKind::AxisExceedsLimit {
                    axis: Axis::Width,
                    actual: 16_385,
                    max: 16_384,
                }
            ))
        );
        assert_eq!(
            limits.validate_dimensions(Dimensions::new(100, 16_385).unwrap()),
            Err(ImageError::ProcessingOrLimit(
                ProcessingOrLimitKind::AxisExceedsLimit {
                    axis: Axis::Height,
                    actual: 16_385,
                    max: 16_384,
                }
            ))
        );
        assert_eq!(
            limits.validate_dimensions(Dimensions::new(12_000, 12_000).unwrap()),
            Err(ImageError::ProcessingOrLimit(
                ProcessingOrLimitKind::TotalPixelsExceedLimit {
                    width: 12_000,
                    height: 12_000,
                    actual: 144_000_000,
                    max: 100_000_000,
                }
            ))
        );
    }
}
