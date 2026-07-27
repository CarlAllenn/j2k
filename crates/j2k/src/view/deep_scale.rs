// SPDX-License-Identifier: MIT OR Apache-2.0

//! Region decode at arbitrary power-of-two depth, beyond the shared
//! [`Downscale`](j2k_core::Downscale) enum's DCT-imposed 1/8 ceiling.

use super::{
    backend_image, decode_image_region_into_with_native_context, decode_warnings_for_settings,
    validate_buffer, validate_region, J2kDecoder,
};
use crate::DecodeSettings;
use crate::{decode::J2kDecodeOutcome, scratch::J2kScratchPool, J2kError};
use j2k_core::{PixelFormat, Rect};

impl J2kDecoder<'_> {
    /// Decode a source-coordinate region at an arbitrary power-of-two
    /// reduced resolution.
    ///
    /// `levels` counts resolution halvings: 0 is full resolution, 3 matches
    /// [`Downscale::Eighth`], 5 is 1/32. [`Downscale`] is shared with DCT
    /// codecs whose 8×8 block geometry caps reduction at 1/8; the JPEG 2000
    /// wavelet ladder has no such limit, so this method accepts any depth
    /// the codestream actually carries. `roi` is expressed in
    /// full-resolution source pixels; the decoded output covers
    /// `roi.scaled_covering_denominator(1 << levels)`.
    ///
    /// # Errors
    /// Returns [`J2kError`] when `levels` is not below the codestream's
    /// resolution-level count, the region is out of bounds, the pixel
    /// format is unsupported, the output buffer is too small, or decode
    /// fails.
    pub fn decode_region_scaled_pow2_into(
        &mut self,
        pool: &mut J2kScratchPool,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        roi: Rect,
        levels: u8,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        if levels == 0 {
            return self.decode_region_into(pool, out, stride, fmt, roi);
        }
        if levels >= self.info.resolution_levels.max(1) {
            return Err(J2kError::Unsupported(j2k_core::Unsupported {
                what: "requested downscale exceeds the codestream's resolution ladder",
            }));
        }
        let denom = 1u32 << u32::from(levels).min(31);
        validate_region(roi, self.info.dimensions)?;
        let scaled_roi = roi.scaled_covering_denominator(denom);
        validate_buffer((scaled_roi.w, scaled_roi.h), out.len(), stride, fmt)?;
        let settings = DecodeSettings::default();
        let warnings = decode_warnings_for_settings(settings);
        let target_dims = (
            self.info.dimensions.0.div_ceil(denom),
            self.info.dimensions.1.div_ceil(denom),
        );
        let image = backend_image(self.bytes, settings, Some(target_dims))?;
        let image_dims = (image.width(), image.height());
        validate_region(scaled_roi, image_dims)?;
        let mut native_context = self.scaled_decode_native_context();
        decode_image_region_into_with_native_context(
            &image,
            &mut native_context,
            out,
            stride,
            fmt,
            scaled_roi,
        )?;
        Ok(j2k_core::DecodeOutcome::new(scaled_roi, warnings))
    }
}
