// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! FP32 INTER_AREA resize, including OpenCV's area-emulation upsampling path.

pub(super) fn output_size(
    height: usize,
    width: usize,
    longest_edge: usize,
    multiple: usize,
) -> (usize, usize) {
    let ratio = (height.max(width) as f64 / longest_edge as f64).max(1.0);
    let aligned = |dimension: usize| {
        ((dimension as f64 / ratio).round_ties_even() as usize).div_ceil(multiple) * multiple
    };
    (aligned(height), aligned(width))
}

fn weights(source: usize, target: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = 1.0 / (target as f64 / source as f64);
    (0..target)
        .map(|destination| {
            let start = destination as f64 * scale;
            let end = start + scale;
            let cell_width = scale.min(source as f64 - start);
            let last = (end.floor() as usize).min(source - 1);
            let first = (start.ceil() as usize).min(last);
            let mut row = Vec::new();
            // Match OpenCV computeResizeAreaTab's cutoff; keeping smaller edge
            // contributions changes large, lightly downsampled images.
            if first as f64 - start > 1e-3 {
                row.push((first - 1, ((first as f64 - start) / cell_width) as f32));
            }
            for index in first..last {
                row.push((index, (1.0 / cell_width) as f32));
            }
            if end - last as f64 > 1e-3 {
                let overlap = (end - last as f64).min(1.0).min(cell_width);
                row.push((last, (overlap / cell_width) as f32));
            }
            row
        })
        .collect()
}

fn linear_area(source: usize, target: usize, destination: usize) -> (usize, usize, f32) {
    let inverse_scale = target as f64 / source as f64;
    let scale = 1.0 / inverse_scale;
    let first = ((destination as f64 * scale).floor() as usize).min(source - 1);
    // OpenCV rounds to FP32 before extracting the fractional part.
    let fraction = ((destination + 1) as f64 - (first + 1) as f64 * inverse_scale) as f32;
    let weight = if fraction <= 0.0 {
        0.0
    } else {
        fraction - fraction.floor()
    };
    (first, (first + 1).min(source - 1), weight)
}

pub(super) fn area_rgb(
    input: &[u8],
    source_height: usize,
    source_width: usize,
    height: usize,
    width: usize,
    divisor: Option<f32>,
) -> Vec<f32> {
    if source_height >= height
        && source_width >= width
        && (source_height != height || source_width != width)
    {
        // At most two edge weights per output column need their own byte table.
        // Keep streaming when table setup could exceed the source-channel work.
        let table_values = width.saturating_mul(2).saturating_add(2).saturating_mul(256);
        if source_height * source_width * 3 >= table_values {
            return downsample_rgb(input, source_height, source_width, height, width, divisor);
        }
        return downsample(
            |y, row| {
                let start = y * source_width * 3;
                let input = &input[start..start + source_width * 3];
                row.clear();
                match divisor {
                    Some(divisor) => row.extend(input.iter().map(|&v| v as f32 / divisor)),
                    None => row.extend(input.iter().map(|&v| v as f32)),
                }
            },
            source_height,
            source_width,
            height,
            width,
        );
    }

    let pixels: Vec<f32> = match divisor {
        Some(divisor) => input.iter().map(|&v| v as f32 / divisor).collect(),
        None => input.iter().map(|&v| v as f32).collect(),
    };
    if source_height == height && source_width == width {
        pixels
    } else {
        area(&pixels, source_height, source_width, height, width)
    }
}

fn downsample_rgb(
    input: &[u8],
    source_height: usize,
    source_width: usize,
    height: usize,
    width: usize,
    divisor: Option<f32>,
) -> Vec<f32> {
    use std::{collections::HashMap, sync::Arc};
    // Cache the exact FP32 rescale-then-weight product for every possible byte.
    // The sums below retain the reference accumulation order.
    let scaled: [f32; 256] = std::array::from_fn(|value| match divisor {
        Some(divisor) => value as f32 / divisor,
        None => value as f32,
    });
    let mut tables = HashMap::<u32, Arc<[f32; 256]>>::new();
    let horizontal = weights(source_width, width)
        .into_iter()
        .map(|columns| {
            columns
                .into_iter()
                .map(|(column, alpha)| {
                    let table = tables
                        .entry(alpha.to_bits())
                        .or_insert_with(|| Arc::new(scaled.map(|value| value * alpha)));
                    (column * 3, Arc::clone(table))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let vertical = weights(source_height, height);
    let mut output = vec![0.0_f32; height * width * 3];
    let mut row = vec![0.0_f32; width * 3];
    let mut cached_source_y = None;
    for (y, source_rows) in vertical.iter().enumerate() {
        for &(source_y, beta) in source_rows {
            if cached_source_y != Some(source_y) {
                let source = &input[source_y * source_width * 3..(source_y + 1) * source_width * 3];
                for (pixel, columns) in row.chunks_exact_mut(3).zip(&horizontal) {
                    let (mut r, mut g, mut b) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for (offset, table) in columns {
                        r += table[source[*offset] as usize];
                        g += table[source[*offset + 1] as usize];
                        b += table[source[*offset + 2] as usize];
                    }
                    pixel.copy_from_slice(&[r, g, b]);
                }
                cached_source_y = Some(source_y);
            }
            for (x, value) in row.iter().enumerate() {
                output[y * width * 3 + x] += value * beta;
            }
        }
    }
    output
}

fn downsample(
    mut load_row: impl FnMut(usize, &mut Vec<f32>),
    source_height: usize,
    source_width: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    let mut source_row = Vec::with_capacity(source_width * 3);
    let mut output = vec![0.0; height * width * 3];
    let horizontal = weights(source_width, width);
    let vertical = weights(source_height, height);
    let mut row = vec![0.0_f32; width * 3];
    let mut cached_source_y = None;
    for (y, source_rows) in vertical.iter().enumerate() {
        for &(source_y, beta) in source_rows {
            // Fractional boundaries share the last source row with the next output row.
            if cached_source_y != Some(source_y) {
                load_row(source_y, &mut source_row);
                for (pixel, source_columns) in row.chunks_exact_mut(3).zip(&horizontal) {
                    let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
                    for &(source_x, alpha) in source_columns {
                        let start = source_x * 3;
                        let source = &source_row[start..start + 3];
                        r += source[0] * alpha;
                        g += source[1] * alpha;
                        b += source[2] * alpha;
                    }
                    pixel.copy_from_slice(&[r, g, b]);
                }
                cached_source_y = Some(source_y);
            }
            for (x, value) in row.iter().enumerate() {
                output[y * width * 3 + x] += value * beta;
            }
        }
    }
    output
}

pub(super) fn area(
    input: &[f32],
    source_height: usize,
    source_width: usize,
    height: usize,
    width: usize,
) -> Vec<f32> {
    if source_height == height && source_width == width {
        return input.to_vec();
    }
    if source_height >= height && source_width >= width {
        return downsample(
            |y, row| {
                let start = y * source_width * 3;
                row.clear();
                row.extend_from_slice(&input[start..start + source_width * 3]);
            },
            source_height,
            source_width,
            height,
            width,
        );
    }
    let mut output = vec![0.0; height * width * 3];
    {
        let horizontal: Vec<_> = (0..width).map(|x| linear_area(source_width, width, x)).collect();
        for (y, output_row) in output.chunks_exact_mut(width * 3).enumerate() {
            let (y0, y1, beta) = linear_area(source_height, height, y);
            let row0 = &input[y0 * source_width * 3..(y0 + 1) * source_width * 3];
            let row1 = &input[y1 * source_width * 3..(y1 + 1) * source_width * 3];
            for (pixel, &(x0, x1, alpha)) in output_row.chunks_exact_mut(3).zip(&horizontal) {
                let upper0 = &row0[x0 * 3..x0 * 3 + 3];
                let upper1 = &row0[x1 * 3..x1 * 3 + 3];
                let lower0 = &row1[x0 * 3..x0 * 3 + 3];
                let lower1 = &row1[x1 * 3..x1 * 3 + 3];
                for channel in 0..3 {
                    let upper = upper0[channel] * (1.0 - alpha) + upper1[channel] * alpha;
                    let lower = lower0[channel] * (1.0 - alpha) + lower1[channel] * alpha;
                    pixel[channel] = upper * (1.0 - beta) + lower * beta;
                }
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downsampling_matches_opencv_tiny_edge_cutoff() {
        // cv2.resize(np.ones((1, 1001, 3), np.float32), (1000, 1),
        //            interpolation=cv2.INTER_AREA)[0, 0]
        let output = area(&[1.0; 1001 * 3], 1, 1001, 1, 1000);
        for channel in &output[..3] {
            assert!((channel - 0.999_001).abs() < 1e-7);
        }
        for (source_height, height) in [(1, 1), (512, 448)] {
            let reference = area(
                &vec![1.0; source_height * 1001 * 3],
                source_height,
                1001,
                height,
                1000,
            );
            let bytes = area_rgb(
                &vec![255; source_height * 1001 * 3],
                source_height,
                1001,
                height,
                1000,
                Some(255.0),
            );
            assert_eq!(
                bytes.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                reference.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn matches_opencv_float32_area_reference() {
        // OpenCV 5.1.0 INTER_AREA; RGB input is (index * 37 + 19) % 256 / 255 in FP32.
        // Cover fractional/integer downsampling, upsampling, mixed axes, singleton axes,
        // and identity with full, small reference outputs.
        #[rustfmt::skip]
        let cases: &[(usize, usize, usize, usize, &[f32])] = &[
            (3, 5, 2, 3, &[
                0.30483663, 0.44993466, 0.5950327, 0.5997386, 0.343268, 0.48836607,
                0.69385624, 0.63816994, 0.38169938, 0.5296732, 0.6747713, 0.5521569,
                0.42300656, 0.5681046, 0.44549024, 0.51712424, 0.46143794, 0.3388236,
            ]),
            (4, 4, 2, 2, &[
                0.40980393, 0.55490196, 0.4490196, 0.527451, 0.42156866, 0.56666666,
                0.6294118, 0.5235294, 0.41764706, 0.49607843, 0.64117646, 0.5352941,
            ]),
            (2, 2, 3, 3, &[
                0.07450981, 0.21960784, 0.3647059, 0.29215688, 0.4372549, 0.58235294,
                0.50980395, 0.654902, 0.8, 0.50980395, 0.15294118, 0.29803923,
                0.4764706, 0.37058824, 0.5156863, 0.4431373, 0.5882353, 0.73333335,
                0.94509804, 0.08627451, 0.23137255, 0.6607843, 0.30392158, 0.4490196,
                0.3764706, 0.52156866, 0.6666667,
            ]),
            (3, 2, 2, 3, &[
                0.3647059, 0.17516339, 0.32026142, 0.41503268, 0.39281046, 0.5379085,
                0.46535948, 0.61045754, 0.75555557, 0.85620916, 0.6666667, 0.14248367,
                0.5718954, 0.5496732, 0.36013073, 0.2875817, 0.43267974, 0.5777778,
            ]),
            (1, 2, 2, 3, &[
                0.07450981, 0.21960784, 0.3647059, 0.29215688, 0.4372549, 0.58235294,
                0.50980395, 0.654902, 0.8, 0.07450981, 0.21960784, 0.3647059,
                0.29215688, 0.4372549, 0.58235294, 0.50980395, 0.654902, 0.8,
            ]),
            (2, 1, 3, 2, &[
                0.07450981, 0.21960784, 0.3647059, 0.07450981, 0.21960784, 0.3647059,
                0.29215688, 0.4372549, 0.58235294, 0.29215688, 0.4372549, 0.58235294,
                0.50980395, 0.654902, 0.8, 0.50980395, 0.654902, 0.8,
            ]),
            (2, 2, 2, 2, &[
                0.07450981, 0.21960784, 0.3647059, 0.50980395, 0.654902, 0.8,
                0.94509804, 0.08627451, 0.23137255, 0.3764706, 0.52156866, 0.6666667,
            ]),
        ];
        for &(sh, sw, h, w, expected) in cases {
            let bytes = (0..sh * sw * 3)
                .map(|index| ((index * 37 + 19) % 256) as u8)
                .collect::<Vec<_>>();
            let input = bytes.iter().map(|&value| value as f32 / 255.0).collect::<Vec<_>>();
            let actual = area_rgb(&bytes, sh, sw, h, w, Some(255.0));
            assert_eq!(actual, area(&input, sh, sw, h, w));
            assert_eq!(actual.len(), expected.len());
            let max_error = actual
                .iter()
                .zip(expected)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_error < 4e-7,
                "{sh}x{sw} -> {h}x{w}: max error {max_error}"
            );
        }

        // Round the emulated-area weight to FP32 before extracting its fraction.
        // At this boundary, retaining FP64 would select the next source pixel.
        let input = (0..14 * 3)
            .map(|index| ((index * 37 + 19) % 256) as f32 / 255.0)
            .collect::<Vec<_>>();
        let actual = area(&input, 14, 1, 58, 1);
        assert_eq!(&actual[29 * 3..30 * 3], &[0.6784314, 0.8235294, 0.96862745]);
    }

    #[test]
    fn byte_weighted_downsampling_preserves_rescale_bits() {
        // Amortize table setup so every divisor also exercises the byte-product path.
        let bytes = (0..256 * 256 * 3)
            .map(|index| ((index * 37 + index / (256 * 3) * 19 + 19) % 256) as u8)
            .collect::<Vec<_>>();
        for divisor in [Some(255.0), Some(127.5), None] {
            let rescaled = bytes
                .iter()
                .map(|&value| divisor.map_or(value as f32, |d| value as f32 / d))
                .collect::<Vec<_>>();
            let actual = area_rgb(&bytes, 256, 256, 56, 56, divisor);
            let expected = area(&rescaled, 256, 256, 56, 56);
            assert_eq!(
                actual.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn follows_python_resize_boundaries() {
        let cases = [
            (29, 29, 56, 56),
            (56, 84, 56, 84),
            (1540, 1700, 952, 1036),
            (29, 1054, 56, 1036),
        ];
        for (h, w, expected_h, expected_w) in cases {
            assert_eq!(output_size(h, w, 1036, 28), (expected_h, expected_w));
        }
    }
}
