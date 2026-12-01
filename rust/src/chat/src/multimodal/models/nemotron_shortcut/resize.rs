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
    }

    #[test]
    fn matches_opencv_float32_area_reference() {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("fixtures/resize.json")).unwrap();
        for case in reference["cases"].as_array().unwrap() {
            let dim = |key: &str, index: usize| case[key][index].as_u64().unwrap() as usize;
            let (sh, sw, h, w) = (
                dim("source", 0),
                dim("source", 1),
                dim("target", 0),
                dim("target", 1),
            );
            let input = (0..sh * sw * 3)
                .map(|index| ((index * 37 + 19) % 256) as f32 / 255.0)
                .collect::<Vec<_>>();
            let actual = area(&input, sh, sw, h, w);
            let expected = case["expected"].as_array().unwrap();
            assert_eq!(actual.len(), expected.len());
            let max_error = actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b.as_f64().unwrap() as f32).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_error < 4e-7,
                "{sh}x{sw} -> {h}x{w}: max error {max_error}"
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
