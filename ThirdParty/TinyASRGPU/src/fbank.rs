//! Kaldi features for the offline encoder. Adapted from dkaraush/tinyasr
//! (GPL-3.0-or-later), see NOTICE.md. Each window sees 25 ms of reflected
//! audio and produces 80 log-mel bands. The standard advance is 10 ms.

use wide::f32x4;

pub const BINS: usize = 80;
const LEN: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;

// Both front ends use the same 400 real samples, zero padded to 512.
// WASM has no single instruction for reversing a word's bits.
pub(crate) const REVERSED: [usize; LEN] = {
    let mut positions = [0; LEN];
    let mut i = 0;
    while i < LEN {
        positions[i] = i.reverse_bits() >> (usize::BITS - FFT.ilog2());
        i += 1;
    }
    positions
};

struct Mel {
    first: usize,
    w: Vec<f32>,
}

pub struct Fbank {
    window: Vec<f32>,
    mel: Vec<Mel>,
    tw: Vec<(f32, f32)>,
}

#[cfg(any(target_arch = "wasm32", test))]
#[derive(Default)]
pub(crate) struct FrameCache {
    pcm: Vec<f32>,
    frames: Vec<f32>,
}

#[cfg(any(target_arch = "wasm32", test))]
impl FrameCache {
    pub fn update(&mut self, bank: &Fbank, pcm: Vec<f32>) -> &[f32] {
        let common = pcm
            .iter()
            .zip(&self.pcm)
            .take_while(|(x, y)| x.to_bits() == y.to_bits())
            .count();
        // Frame i ends at i*SHIFT + (LEN+SHIFT)/2. Reflected samples
        // change as a window grows, so keep only fully covered frames.
        let keep = common.saturating_sub((LEN - SHIFT) / 2) / SHIFT;
        self.pcm = pcm;
        bank.fill(&self.pcm, keep, &mut self.frames);
        &self.frames
    }
}

fn mel_scale(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

impl Fbank {
    pub fn new() -> Fbank {
        let window = (0..LEN)
            .map(|i| {
                (0.5 - 0.5 * (2.0 * core::f64::consts::PI * i as f64 / (LEN - 1) as f64).cos())
                    .powf(0.85) as f32
            })
            .collect();
        let (lo, hi) = (mel_scale(20.0), mel_scale(8000.0 - 400.0));
        let delta = (hi - lo) / (BINS + 1) as f64;
        let mel = (0..BINS)
            .map(|b| {
                let (l, c, r) = (
                    lo + b as f64 * delta,
                    lo + (b + 1) as f64 * delta,
                    lo + (b + 2) as f64 * delta,
                );
                let mut first = usize::MAX;
                let mut w = Vec::new();
                for i in 0..FFT / 2 {
                    let m = mel_scale(i as f64 * 16000.0 / FFT as f64);
                    if m > l && m < r {
                        if first == usize::MAX {
                            first = i;
                        }
                        w.push(if m <= c {
                            (m - l) / (c - l)
                        } else {
                            (r - m) / (r - c)
                        } as f32);
                    }
                }
                Mel { first, w }
            })
            .collect();
        let tw = (0..FFT / 2)
            .map(|k| {
                let a = -2.0 * core::f64::consts::PI * k as f64 / FFT as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        Fbank { window, mel, tw }
    }

    /// Number of frames for `n` samples once the input is complete.
    pub fn num_frames(n: usize) -> usize {
        (n + SHIFT / 2) / SHIFT
    }

    /// Space 25 ms frames uniformly with an advance of at most 20 ms.
    /// Every sample contributes and short utterances still meet the encoder minimum.
    pub(crate) fn compact_frames(samples: usize) -> usize {
        samples
            .div_ceil(2 * SHIFT)
            .max(Self::num_frames(crate::audio::MIN_SAMPLES))
    }

    #[cfg(all(feature = "gpu", any(target_os = "linux", target_os = "windows")))]
    pub(crate) fn cuda_filter(&self) -> Vec<f32> {
        let mut bank = self.window.clone();
        for &(cos, sin) in &self.tw {
            bank.extend([cos, sin]);
        }
        debug_assert_eq!(bank.len(), LEN + FFT);
        bank.resize(LEN + FFT + 3 * BINS, 0.);
        for (i, filter) in self.mel.iter().enumerate() {
            let base = LEN + FFT + 3 * i;
            let start = bank.len();
            bank[base..base + 3].copy_from_slice(&[
                filter.first as f32,
                filter.w.len() as f32,
                start as f32,
            ]);
            bank.extend_from_slice(&filter.w);
        }
        bank
    }

    pub(crate) fn compact(&self, x: &[f32]) -> Vec<f32> {
        let frames = Self::compact_frames(x.len());
        let mut out = vec![0.; frames * BINS];
        for (group, rows) in out.as_chunks_mut::<BINS>().0.chunks_mut(4).enumerate() {
            self.four_frames(x, group * 4, rows, Some(frames));
        }
        out
    }

    /// Each SIMD lane follows the original arithmetic for one independent
    /// frame. Write directly in bit-reversed order for the radix-2 FFT.
    fn four_frames(
        &self,
        x: &[f32],
        first: usize,
        out: &mut [[f32; BINS]],
        compact: Option<usize>,
    ) {
        let mut input = [[0.; LEN]; 4];
        let n = x.len() as isize;
        for (lane, row) in input.iter_mut().take(out.len()).enumerate() {
            let i = first + lane;
            let center = match compact {
                // Same integer expression as asr_mel in cuda/features.cu.
                Some(frames) => ((2 * i + 1) * x.len()) / (2 * frames),
                None => i * SHIFT + SHIFT / 2,
            };
            let start = center as isize - (LEN / 2) as isize;
            if start >= 0 && start + LEN as isize <= n {
                row.copy_from_slice(&x[start as usize..start as usize + LEN]);
            } else {
                for (j, v) in row.iter_mut().enumerate() {
                    let s = start + j as isize;
                    // All accepted windows are longer than a whole frame.
                    let s = if s < 0 {
                        -s - 1
                    } else if s >= n {
                        2 * n - 1 - s
                    } else {
                        s
                    };
                    *v = x[s as usize];
                }
            }
        }
        let sample = |j: usize| f32x4::from([input[0][j], input[1][j], input[2][j], input[3][j]]);
        let mut sum = f32x4::ZERO;
        for j in 0..LEN {
            sum += sample(j);
        }
        let mean = sum / f32x4::splat(LEN as f32);
        let mut prev = sample(0) - mean;
        let mut re = [f32x4::ZERO; FFT];
        let mut im = [f32x4::ZERO; FFT];
        for (j, &weight) in self.window.iter().enumerate() {
            let v = sample(j) - mean;
            let dst = REVERSED[j];
            re[dst] = (v - f32x4::splat(0.97) * prev) * f32x4::splat(weight);
            prev = v;
        }
        self.real_fft(&mut re, &mut im);
        for i in 0..FFT / 2 {
            re[i] = re[i] * re[i] + im[i] * im[i];
        }
        for (b, m) in self.mel.iter().enumerate() {
            let mut energy = f32x4::ZERO;
            for (a, p) in m.w.iter().zip(&re[m.first..]) {
                energy += f32x4::splat(*a) * (*p);
            }
            for (row, e) in out.iter_mut().zip(energy.to_array()) {
                row[b] = e.max(f32::EPSILON).ln();
            }
        }
    }

    pub fn features(&self, x: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        self.fill(x, 0, &mut out);
        out
    }

    fn fill(&self, x: &[f32], keep: usize, out: &mut Vec<f32>) {
        out.resize(Self::num_frames(x.len()) * BINS, 0.);
        for (group, rows) in out.as_chunks_mut::<BINS>().0[keep..]
            .chunks_mut(4)
            .enumerate()
        {
            self.four_frames(x, keep + group * 4, rows, None);
        }
    }

    // Reuse only complete frames shared with the first pass. The first
    // frame and the last two can reflect samples around a cut, so always
    // compute them against the new window. The final hop may be partial.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn recut(&self, pcm: &[f32], start: usize, saved: &[(usize, Vec<f32>)]) -> Vec<f32> {
        if saved.is_empty() || !start.is_multiple_of(SHIFT) {
            return self.features(pcm);
        }
        let count = Self::num_frames(pcm.len());
        let mut out = vec![0.; count * BINS];
        let rows = out.as_chunks_mut::<BINS>().0;
        let fill = |rows: &mut [[f32; BINS]], begin: usize, end: usize| {
            for (i, chunk) in rows[begin..end].chunks_mut(4).enumerate() {
                self.four_frames(pcm, begin + i * 4, chunk, None);
            }
        };
        let from = start / SHIFT;
        let first = saved
            .partition_point(|(at, _)| *at <= start)
            .saturating_sub(1);
        let mut cursor = 0;
        for (at, data) in &saved[first..] {
            if *at >= start + pcm.len() {
                break;
            }
            if !at.is_multiple_of(SHIFT) {
                continue;
            }
            let base = at / SHIFT;
            let src = data.as_chunks::<BINS>().0;
            let left = (base + 1).max(from + 1);
            let right = (base + src.len()).min(from + count).saturating_sub(2);
            if right <= left {
                continue;
            }
            fill(rows, cursor, left - from);
            rows[left - from..right - from].copy_from_slice(&src[left - base..right - base]);
            cursor = right - from;
        }
        fill(rows, cursor, count);
        out
    }

    // Only bins 0 through Nyquist have consumers. Combining the first
    // two stages avoids complex arithmetic on the known-zero imaginary
    // input. Keep even the small cosine of pi/2 from the original table.
    pub(crate) fn real_fft(&self, re: &mut [f32x4; FFT], im: &mut [f32x4; FFT]) {
        let (cos, sin) = self.tw[FFT / 4];
        for (r, i) in re
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<4>().0)
        {
            let (a, b) = (r[0] + r[1], r[0] - r[1]);
            let (c, d) = (r[2] + r[3], r[2] - r[3]);
            *r = [a + c, b + d * cos, a - c, b - d * cos];
            i[1] = d * sin;
            i[3] = -i[1];
        }
        self.stage::<8>(re, im);
        self.stage::<16>(re, im);
        self.stage::<32>(re, im);
        self.stage::<64>(re, im);
        self.stage::<128>(re, im);
        self.stage::<256>(re, im);
        self.stage::<512>(re, im);
    }

    #[inline(always)]
    fn stage<const N: usize>(&self, re: &mut [f32x4; FFT], im: &mut [f32x4; FFT]) {
        for (r, i) in re
            .as_chunks_mut::<N>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<N>().0)
        {
            for a in 0..N / 2 {
                let b = a + N / 2;
                let (c, d) = self.tw[a * (FFT / N)];
                let (xr, xi) = (r[b] * c - i[b] * d, r[b] * d + i[b] * c);
                if N < FFT || a == 0 {
                    r[b] = r[a] - xr;
                    i[b] = i[a] - xi;
                }
                r[a] += xr;
                i[a] += xi;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_features_match_complete_frames_at_both_edges() {
        let bank = Fbank::new();
        let mut input: Vec<_> = (0..24000).map(|i| (i as f32 * 0.02).cos()).collect();
        let mut cache = FrameCache::default();
        for n in [
            2560, 2799, 2800, 2801, 4097, 14080, 21014, 21014, 21013, 4101, 24000,
        ] {
            input[n / 2] += 0.0125;
            let exact = bank.features(&input[..n]);
            let live = cache.update(&bank, input[..n].to_vec());
            assert_eq!(live.len(), exact.len());
            assert!(
                live.iter()
                    .zip(exact)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
    }

    #[test]
    fn real_fft_preserves_all_used_bins_including_nyquist() {
        let bank = Fbank::new();
        let mut re = [f32x4::ZERO; FFT];
        let mut im = re;
        for (i, &slot) in REVERSED.iter().enumerate() {
            let v = (i as f32 * 1.21).sin();
            re[slot] = f32x4::from_array([v, -v, v * v, (i % 2) as f32]);
        }
        // Reference complex radix-2 transform, with no real-input shortcuts.
        let (mut r, mut j) = (re, im);
        for power in 1..=FFT.ilog2() {
            let len = 1 << power;
            for base in (0..FFT).step_by(len) {
                for k in 0..len / 2 {
                    let (c, s) = bank.tw[k * (FFT / len)];
                    let (a, b) = (base + k, base + k + len / 2);
                    let (x, y) = (r[b] * c - j[b] * s, r[b] * s + j[b] * c);
                    r[b] = r[a] - x;
                    j[b] = j[a] - y;
                    r[a] += x;
                    j[a] += y;
                }
            }
        }
        bank.real_fft(&mut re, &mut im);
        assert_eq!(re[..=FFT / 2], r[..=FFT / 2]);
        assert_eq!(im[..=FFT / 2], j[..=FFT / 2]);
    }

    #[test]
    fn matches_scalar_filter_bank_through_partial_final_vector() {
        let mut state = 23u32;
        let pcm: Vec<_> = (0..8191)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state as i32 as f32) / (i32::MAX as f32)
            })
            .collect();
        let f = Fbank::new();
        for (n, frames, tail) in [
            (2560, 16, 7.7282844),
            (2690, 17, 7.8621254),
            (2880, 18, 7.6726995),
            (8191, 51, 7.1295214),
        ] {
            let vals = f.features(&pcm[..n]);
            assert_eq!(vals.len(), frames * BINS);
            assert!((vals[0] + 4.072966).abs() < 1e-5);
            assert!((vals.last().unwrap() - tail).abs() < 1e-5);
        }
    }
}
