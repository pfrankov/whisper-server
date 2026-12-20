use super::{CROP, onnx::Tensors};
use crate::fbank::{Fbank, REVERSED};
use wide::f32x4 as V;

pub(super) const CLIP: usize = (CROP - 1) * 160;

pub(super) struct Frontend {
    fft: Fbank,
    bands: Vec<(usize, Vec<f32>)>,
    window: Vec<f32>,
}

impl Frontend {
    pub fn new(t: &Tensors) -> Result<Self, &'static str> {
        // The DC row of the exported real DFT contains the exact window.
        let mut window = t.read(1, 514 * 400)?;
        window.truncate(400);
        let bands = t
            .read(0, 80 * 257)?
            .as_chunks::<257>()
            .0
            .iter()
            .map(|row| {
                let first = row.iter().position(|&v| v != 0.).unwrap_or(0);
                let end = row.iter().rposition(|&v| v != 0.).unwrap_or(0);
                (first, row[first..=end].to_vec())
            })
            .collect();
        Ok(Self {
            fft: Fbank::new(),
            bands,
            window,
        })
    }

    // TitaNet uses pre-emphasis before framing, reflection padding without
    // repeating edge samples, a Hann window, and per-crop variance scaling.
    pub fn features(&self, samples: &[f32], out: &mut [f32]) {
        debug_assert_eq!(samples.len(), CLIP);
        debug_assert_eq!(out.len(), CROP * 80);
        let mut x = vec![0.; samples.len() + 400];
        x[200] = samples[0];
        for (v, pair) in x[201..].iter_mut().zip(samples.windows(2)) {
            *v = pair[1] - 0.97 * pair[0];
        }
        for i in 0..200 {
            x[i] = x[400 - i];
            x[200 + CLIP + i] = x[198 + CLIP - i];
        }
        for (group, rows) in out.as_chunks_mut::<{ 4 * 80 }>().0.iter_mut().enumerate() {
            let mut re = [V::ZERO; 512];
            let mut im = [V::ZERO; 512];
            for (j, &w) in self.window.iter().enumerate() {
                let t = group * 640 + j;
                re[REVERSED[j]] = V::from([x[t], x[t + 160], x[t + 320], x[t + 480]]) * w;
            }
            self.fft.real_fft(&mut re, &mut im);
            for i in 0..257 {
                re[i] = re[i] * re[i] + im[i] * im[i];
            }
            for (band, (first, weights)) in self.bands.iter().enumerate() {
                let mut mel = V::ZERO;
                for (&a, &v) in weights.iter().zip(&re[*first..]) {
                    mel += v * a;
                }
                let log_mel = (mel + V::splat(1. / 16777216.)).ln();
                for (row, v) in rows
                    .as_chunks_mut::<80>()
                    .0
                    .iter_mut()
                    .zip(log_mel.to_array())
                {
                    row[band] = v;
                }
            }
        }
        let mut mean = [0.; 80];
        let mut scale = [0.; 80];
        for row in out.as_chunks::<80>().0 {
            for (s, &v) in mean.iter_mut().zip(row) {
                *s += v;
            }
        }
        for s in &mut mean {
            *s /= CROP as f32;
        }
        for row in out.as_chunks_mut::<80>().0 {
            for ((x, &avg), var) in row.iter_mut().zip(&mean).zip(&mut scale) {
                *x -= avg;
                *var += *x * *x;
            }
        }
        for s in &mut scale {
            *s = 1. / ((*s / (CROP - 1) as f32).sqrt() + 1e-5);
        }
        for row in out.as_chunks_mut::<80>().0 {
            for (v, &s) in row.iter_mut().zip(&scale) {
                *v *= s;
            }
        }
    }
}
