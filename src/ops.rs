use image::imageops::{self, FilterType};
use image::{ImageBuffer, Rgb, Rgba};
use std::num::NonZeroU32;

use crate::error::{Axis, ImageError, InvalidParamKind, ProcessingOrLimitKind};
use crate::model::{Dimensions, Image, PixelFormat, ResizeFilter, ResizeMode, ResizeOptions};

/// Computes integer round-half-up division `round(num / denom)` with a minimum bound of `1`.
///
/// Callers must ensure `denom > 0`.
const fn round_div_at_least_one(num: u128, denom: u128) -> u128 {
    let rounded = (num + denom / 2) / denom;
    if rounded < 1 { 1 } else { rounded }
}

/// Safely narrows a `u128` dimension to [`NonZeroU32`], returning a typed [`ImageError`] on overflow or zero.
fn to_non_zero_u32(value: u128, axis: Axis) -> Result<NonZeroU32, ImageError> {
    let narrowed = u32::try_from(value).map_err(|_| {
        ImageError::invalid_param(InvalidParamKind::TargetDimensionOverflow {
            axis,
            computed: value,
        })
    })?;
    NonZeroU32::new(narrowed)
        .ok_or_else(|| ImageError::invalid_param(InvalidParamKind::TargetDimensionZero { axis }))
}

/// Computes target pixel dimensions from source dimensions and resize options without allocating pixels.
///
/// - [`ResizeMode::Exact`]: uses the explicit `width` and `height`, ignoring `allow_upscale`.
/// - [`ResizeMode::Fit`]: preserves aspect ratio within the requested bounds, avoids upscaling
///   by default unless `allow_upscale` is `true`, uses `u128` cross-multiplication to pick the
///   constraining axis, and clamps each output edge to at least `1 px`.
pub fn compute_target_dimensions(
    src: Dimensions,
    opts: &ResizeOptions,
) -> Result<Dimensions, ImageError> {
    opts.validate()?;

    match opts.mode {
        ResizeMode::Exact => {
            let w = opts.width.ok_or_else(|| {
                ImageError::invalid_param(InvalidParamKind::ExactMissingDimension)
            })?;
            let h = opts.height.ok_or_else(|| {
                ImageError::invalid_param(InvalidParamKind::ExactMissingDimension)
            })?;
            Ok(Dimensions::from_non_zero(w, h))
        }
        ResizeMode::Fit => {
            let sw = u128::from(src.width());
            let sh = u128::from(src.height());

            match (opts.width, opts.height) {
                (Some(tw_nz), None) => {
                    let tw = u128::from(tw_nz.get());
                    if !opts.allow_upscale && sw <= tw {
                        return Ok(src);
                    }
                    let raw_h = round_div_at_least_one(sh * tw, sw);
                    let th_nz = to_non_zero_u32(raw_h, Axis::Height)?;
                    Ok(Dimensions::from_non_zero(tw_nz, th_nz))
                }
                (None, Some(th_nz)) => {
                    let th = u128::from(th_nz.get());
                    if !opts.allow_upscale && sh <= th {
                        return Ok(src);
                    }
                    let raw_w = round_div_at_least_one(sw * th, sh);
                    let tw_nz = to_non_zero_u32(raw_w, Axis::Width)?;
                    Ok(Dimensions::from_non_zero(tw_nz, th_nz))
                }
                (Some(tw_nz), Some(th_nz)) => {
                    let tw = u128::from(tw_nz.get());
                    let th = u128::from(th_nz.get());
                    if !opts.allow_upscale && sw <= tw && sh <= th {
                        return Ok(src);
                    }
                    // Compare tw / sw <= th / sh via cross-multiplication to avoid floating-point drift.
                    if tw * sh <= th * sw {
                        let raw_h = round_div_at_least_one(sh * tw, sw).min(th);
                        let th_out = to_non_zero_u32(raw_h, Axis::Height)?;
                        Ok(Dimensions::from_non_zero(tw_nz, th_out))
                    } else {
                        let raw_w = round_div_at_least_one(sw * th, sh).min(tw);
                        let tw_out = to_non_zero_u32(raw_w, Axis::Width)?;
                        Ok(Dimensions::from_non_zero(tw_out, th_nz))
                    }
                }
                (None, None) => Err(ImageError::invalid_param(
                    InvalidParamKind::FitMissingBothDimensions,
                )),
            }
        }
    }
}

/// Maps domain filter preset to the underlying resampling kernel without leaking external types.
const fn to_image_filter(filter: ResizeFilter) -> FilterType {
    match filter {
        ResizeFilter::Fast => FilterType::Nearest,
        ResizeFilter::Balanced => FilterType::Triangle,
        ResizeFilter::High => FilterType::Lanczos3,
    }
}

/// Resizes an in-memory [`Image`] according to `opts`.
///
/// When the target dimensions equal the source dimensions, resampling is skipped and `src.clone()`
/// is returned directly; otherwise, pixels are borrowed zero-copy as an `ImageBuffer` slice view.
pub fn resize_image(src: &Image, opts: &ResizeOptions) -> Result<Image, ImageError> {
    let target = compute_target_dimensions(src.dimensions(), opts)?;
    if target == src.dimensions() {
        return Ok(src.clone());
    }

    let sw = src.dimensions().width();
    let sh = src.dimensions().height();
    let tw = target.width();
    let th = target.height();
    let filter = to_image_filter(opts.filter);

    let out_raw = match src.format() {
        PixelFormat::Rgb8 => {
            let view = ImageBuffer::<Rgb<u8>, &[u8]>::from_raw(sw, sh, src.as_bytes()).ok_or_else(
                || {
                    ImageError::processing_or_limit(ProcessingOrLimitKind::PixelViewBuildFailed {
                        width: sw,
                        height: sh,
                        byte_len: src.as_bytes().len(),
                    })
                },
            )?;
            imageops::resize(&view, tw, th, filter).into_raw()
        }
        PixelFormat::Rgba8 => {
            let view = ImageBuffer::<Rgba<u8>, &[u8]>::from_raw(sw, sh, src.as_bytes())
                .ok_or_else(|| {
                    ImageError::processing_or_limit(ProcessingOrLimitKind::PixelViewBuildFailed {
                        width: sw,
                        height: sh,
                        byte_len: src.as_bytes().len(),
                    })
                })?;
            imageops::resize(&view, tw, th, filter).into_raw()
        }
    };

    Image::from_raw(target, src.format(), out_raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(v: u32) -> NonZeroU32 {
        NonZeroU32::new(v).expect("test dimension must be non-zero")
    }

    fn dims(w: u32, h: u32) -> Dimensions {
        Dimensions::new(w, h).expect("test Dimensions must be valid")
    }

    #[test]
    fn fit_single_width_downscale() {
        let opts = ResizeOptions {
            width: Some(nz(200)),
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(1000, 500), &opts).unwrap(),
            dims(200, 100)
        );
    }

    #[test]
    fn fit_single_height_downscale() {
        let opts = ResizeOptions {
            height: Some(nz(100)),
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(1000, 500), &opts).unwrap(),
            dims(200, 100)
        );
    }

    #[test]
    fn fit_bounding_box_downscale_for_both_constraints() {
        let opts = ResizeOptions {
            width: Some(nz(300)),
            height: Some(nz(300)),
            ..Default::default()
        };
        let out_wide = compute_target_dimensions(dims(1000, 500), &opts).unwrap();
        assert_eq!(out_wide, dims(300, 150));
        assert!(out_wide.width() <= 300 && out_wide.height() <= 300);

        let out_tall = compute_target_dimensions(dims(500, 1000), &opts).unwrap();
        assert_eq!(out_tall, dims(150, 300));
        assert!(out_tall.width() <= 300 && out_tall.height() <= 300);
    }

    #[test]
    fn fit_no_upscale_by_default_single_and_both_sides() {
        let single_w = ResizeOptions {
            width: Some(nz(800)),
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &single_w).unwrap(),
            dims(200, 100)
        );

        let single_h = ResizeOptions {
            height: Some(nz(800)),
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &single_h).unwrap(),
            dims(200, 100)
        );

        let both = ResizeOptions {
            width: Some(nz(800)),
            height: Some(nz(800)),
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &both).unwrap(),
            dims(200, 100)
        );
    }

    #[test]
    fn fit_allow_upscale_scales_up_proportionally() {
        let single_w = ResizeOptions {
            width: Some(nz(800)),
            allow_upscale: true,
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &single_w).unwrap(),
            dims(800, 400)
        );

        let single_h = ResizeOptions {
            height: Some(nz(400)),
            allow_upscale: true,
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &single_h).unwrap(),
            dims(800, 400)
        );

        let both = ResizeOptions {
            width: Some(nz(800)),
            height: Some(nz(800)),
            allow_upscale: true,
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &both).unwrap(),
            dims(800, 400)
        );
    }

    #[test]
    fn fit_extreme_aspect_ratio_preserves_at_least_1px() {
        let wide_thin = ResizeOptions {
            width: Some(nz(100)),
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(1000, 1), &wide_thin).unwrap(),
            dims(100, 1)
        );

        let tall_thin = ResizeOptions {
            height: Some(nz(100)),
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(1, 1000), &tall_thin).unwrap(),
            dims(1, 100)
        );
    }

    #[test]
    fn exact_mode_downscale_and_upscale_ignores_allow_upscale() {
        let exact_down = ResizeOptions {
            width: Some(nz(50)),
            height: Some(nz(50)),
            mode: ResizeMode::Exact,
            allow_upscale: false,
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &exact_down).unwrap(),
            dims(50, 50)
        );

        let exact_up = ResizeOptions {
            width: Some(nz(400)),
            height: Some(nz(300)),
            mode: ResizeMode::Exact,
            allow_upscale: false,
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(200, 100), &exact_up).unwrap(),
            dims(400, 300)
        );
    }

    #[test]
    fn compute_target_dimensions_rejects_invalid_options_and_u32_overflow() {
        assert_eq!(
            compute_target_dimensions(dims(100, 100), &ResizeOptions::default()),
            Err(ImageError::InvalidParam(
                InvalidParamKind::FitMissingBothDimensions
            ))
        );

        for bad in [
            ResizeOptions {
                mode: ResizeMode::Exact,
                ..Default::default()
            },
            ResizeOptions {
                width: Some(nz(100)),
                mode: ResizeMode::Exact,
                ..Default::default()
            },
            ResizeOptions {
                height: Some(nz(100)),
                mode: ResizeMode::Exact,
                ..Default::default()
            },
        ] {
            assert_eq!(
                compute_target_dimensions(dims(200, 100), &bad),
                Err(ImageError::InvalidParam(
                    InvalidParamKind::ExactMissingDimension
                ))
            );
        }

        let overflow_w = ResizeOptions {
            width: Some(nz(10_000)),
            allow_upscale: true,
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(1, 1_000_000), &overflow_w),
            Err(ImageError::InvalidParam(
                InvalidParamKind::TargetDimensionOverflow {
                    axis: Axis::Height,
                    computed: 10_000_000_000,
                }
            ))
        );

        let overflow_h = ResizeOptions {
            height: Some(nz(10_000)),
            allow_upscale: true,
            ..Default::default()
        };
        assert_eq!(
            compute_target_dimensions(dims(1_000_000, 1), &overflow_h),
            Err(ImageError::InvalidParam(
                InvalidParamKind::TargetDimensionOverflow {
                    axis: Axis::Width,
                    computed: 10_000_000_000,
                }
            ))
        );
    }

    #[test]
    fn resize_filter_maps_to_expected_imageops_variants() {
        assert!(matches!(
            to_image_filter(ResizeFilter::Fast),
            FilterType::Nearest
        ));
        assert!(matches!(
            to_image_filter(ResizeFilter::Balanced),
            FilterType::Triangle
        ));
        assert!(matches!(
            to_image_filter(ResizeFilter::High),
            FilterType::Lanczos3
        ));
    }

    #[test]
    fn resize_image_passthrough_when_target_dimensions_unchanged() {
        let pixels = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let src = Image::from_rgb_pixels(2, 2, pixels.clone()).unwrap();

        let opts = ResizeOptions {
            width: Some(nz(10)),
            allow_upscale: false,
            filter: ResizeFilter::High,
            ..Default::default()
        };
        let out = resize_image(&src, &opts).expect("passthrough should succeed");
        assert_eq!(out.dimensions(), dims(2, 2));
        assert_eq!(out.format(), PixelFormat::Rgb8);
        assert_eq!(out.as_bytes(), pixels.as_slice());
    }

    #[test]
    fn resize_image_rgb8_and_rgba8_preserve_format_invariants_and_pixels() {
        let solid_rgb = [12_u8, 134, 245];
        let rgb_pixels: Vec<u8> = solid_rgb.iter().copied().cycle().take(8 * 4 * 3).collect();
        let src_rgb = Image::from_rgb_pixels(8, 4, rgb_pixels).unwrap();

        let out_rgb = resize_image(
            &src_rgb,
            &ResizeOptions {
                width: Some(nz(4)),
                filter: ResizeFilter::Fast,
                ..Default::default()
            },
        )
        .expect("Rgb8 resize should succeed");
        assert_eq!(out_rgb.dimensions(), dims(4, 2));
        assert_eq!(out_rgb.format(), PixelFormat::Rgb8);
        assert_eq!(out_rgb.as_bytes().len(), 4 * 2 * 3);
        assert!(out_rgb.as_bytes().chunks_exact(3).all(|px| px == solid_rgb));

        let solid_rgba = [200_u8, 50, 25, 128];
        let rgba_pixels: Vec<u8> = solid_rgba.iter().copied().cycle().take(4 * 4 * 4).collect();
        let src_rgba = Image::from_rgba_pixels(4, 4, rgba_pixels).unwrap();

        for filter in [
            ResizeFilter::Fast,
            ResizeFilter::Balanced,
            ResizeFilter::High,
        ] {
            let out_rgba = resize_image(
                &src_rgba,
                &ResizeOptions {
                    width: Some(nz(6)),
                    height: Some(nz(8)),
                    mode: ResizeMode::Exact,
                    filter,
                    ..Default::default()
                },
            )
            .expect("Rgba8 Exact resize should succeed");
            assert_eq!(out_rgba.dimensions(), dims(6, 8));
            assert_eq!(out_rgba.format(), PixelFormat::Rgba8);
            assert_eq!(out_rgba.as_bytes().len(), 6 * 8 * 4);
            assert!(out_rgba.as_bytes().chunks_exact(4).all(|px| px[3] == 128));
        }
    }

    #[test]
    fn resize_image_propagates_invalid_options_without_resampling() {
        let src = Image::from_rgb_pixels(2, 2, vec![0_u8; 12]).unwrap();
        assert_eq!(
            resize_image(&src, &ResizeOptions::default()),
            Err(ImageError::InvalidParam(
                InvalidParamKind::FitMissingBothDimensions
            ))
        );
    }
}
