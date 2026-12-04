//! Baseline verification tests for pure-Rust `image` codecs, decoder limits, and atomic temp persistence.

use std::io::Cursor;

use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::webp::WebPEncoder;
use image::{
    DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, ImageError as ExternalImageError,
    ImageFormat, ImageReader, Limits,
};
use tempfile::NamedTempFile;

/// Builds minimal PNG bytes with a valid IHDR header and placeholder IDAT/IEND chunks
/// to exercise header limit checks before large pixel decompression.
fn build_minimal_png_header_bytes(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8);
    ihdr.push(6);
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    append_png_chunk(&mut out, *b"IHDR", &ihdr);

    append_png_chunk(
        &mut out,
        *b"IDAT",
        &[0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01],
    );
    append_png_chunk(&mut out, *b"IEND", &[]);
    out
}

fn append_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).expect("chunk data fits in u32");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);

    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(&chunk_type);
    crc_input.extend_from_slice(data);
    let crc = crc32_ieee(&crc_input);
    out.extend_from_slice(&crc.to_be_bytes());
}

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

#[test]
fn verify_pure_rust_jpeg_png_and_lossless_webp_roundtrip() {
    let rgb_pixels: Vec<u8> = (0..4 * 4)
        .flat_map(|i| [(i * 15) as u8, 120_u8, (255 - i * 15) as u8])
        .collect();
    let rgba_pixels: Vec<u8> = (0..4 * 4)
        .flat_map(|i| [(i * 15) as u8, 80_u8, (255 - i * 15) as u8, 200_u8])
        .collect();

    let mut jpeg_buf = Vec::new();
    JpegEncoder::new_with_quality(&mut jpeg_buf, 90)
        .write_image(&rgb_pixels, 4, 4, ExtendedColorType::Rgb8)
        .expect("JPEG Rgb8 encode should succeed");
    let jpeg_decoded = ImageReader::with_format(Cursor::new(&jpeg_buf), ImageFormat::Jpeg)
        .decode()
        .expect("JPEG decode should succeed");
    assert_eq!((jpeg_decoded.width(), jpeg_decoded.height()), (4, 4));
    assert!(matches!(jpeg_decoded, DynamicImage::ImageRgb8(_)));

    let mut png_buf = Vec::new();
    PngEncoder::new(&mut png_buf)
        .write_image(&rgba_pixels, 4, 4, ExtendedColorType::Rgba8)
        .expect("PNG Rgba8 encode should succeed");
    let png_decoded = ImageReader::with_format(Cursor::new(&png_buf), ImageFormat::Png)
        .decode()
        .expect("PNG decode should succeed");
    assert_eq!(png_decoded.into_rgba8().into_raw(), rgba_pixels);

    let mut webp_rgb_buf = Vec::new();
    WebPEncoder::new_lossless(&mut webp_rgb_buf)
        .write_image(&rgb_pixels, 4, 4, ExtendedColorType::Rgb8)
        .expect("lossless WebP Rgb8 encode should succeed");
    let webp_rgb_decoded = ImageReader::with_format(Cursor::new(&webp_rgb_buf), ImageFormat::WebP)
        .decode()
        .expect("WebP Rgb8 decode should succeed");
    assert_eq!(webp_rgb_decoded.into_rgb8().into_raw(), rgb_pixels);

    let mut webp_rgba_buf = Vec::new();
    WebPEncoder::new_lossless(&mut webp_rgba_buf)
        .write_image(&rgba_pixels, 4, 4, ExtendedColorType::Rgba8)
        .expect("lossless WebP Rgba8 encode should succeed");
    let webp_rgba_decoded =
        ImageReader::with_format(Cursor::new(&webp_rgba_buf), ImageFormat::WebP)
            .decode()
            .expect("WebP Rgba8 decode should succeed");
    assert_eq!(webp_rgba_decoded.into_rgba8().into_raw(), rgba_pixels);
}

#[test]
fn verify_image_limits_rejects_oversized_dimensions_and_allocations() {
    let default_limits = Limits::default();
    assert!(default_limits.max_image_width.is_none());
    assert!(default_limits.max_image_height.is_none());

    let mut configured = Limits::no_limits();
    configured.max_image_width = Some(16_384);
    configured.max_image_height = Some(16_384);
    configured.max_alloc = Some(512 * 1024 * 1024);

    let wide_png = build_minimal_png_header_bytes(20_000, 100);
    let mut reader_wide = ImageReader::new(Cursor::new(&wide_png))
        .with_guessed_format()
        .expect("PNG format detection should succeed");
    reader_wide.limits(configured.clone());
    let wide_err = reader_wide
        .into_decoder()
        .and_then(|mut dec| {
            dec.set_limits(configured.clone())?;
            DynamicImage::from_decoder(dec)
        })
        .expect_err("20000x100 PNG must be rejected by limits");
    assert!(matches!(wide_err, ExternalImageError::Limits(_)));

    let alloc_bomb_png = build_minimal_png_header_bytes(12_000, 12_000);
    let mut reader_alloc = ImageReader::new(Cursor::new(&alloc_bomb_png))
        .with_guessed_format()
        .expect("PNG format detection should succeed");
    reader_alloc.limits(configured);
    let alloc_err = reader_alloc
        .decode()
        .expect_err("12000x12000 RGBA8 (>512 MiB) must be rejected by max_alloc");
    assert!(matches!(alloc_err, ExternalImageError::Limits(_)));
}

#[test]
fn verify_tempfile_persist_overwrites_existing_target() {
    let dir = tempfile::tempdir().expect("tempdir creation should succeed");
    let target_path = dir.path().join("existing_target.png");
    std::fs::write(&target_path, b"OLD_CONTENT").expect("seed write should succeed");

    let mut tmp = NamedTempFile::new_in(dir.path()).expect("temp file creation should succeed");
    std::io::Write::write_all(&mut tmp, b"NEW_CONTENT").expect("temp write should succeed");

    assert!(tmp.persist(&target_path).is_ok());
    let final_bytes = std::fs::read(&target_path).expect("read back should succeed");
    assert_eq!(final_bytes, b"NEW_CONTENT");
}
