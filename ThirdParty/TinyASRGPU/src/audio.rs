//! Use a low-energy boundary near the end of each window. The next window
//! starts at precisely that sample. Even the last window has enough context.
use wide::f32x4;

pub const RATE: usize = 16_000;
pub const MIN_SAMPLES: usize = 2_560;
pub const WINDOW: usize = 16 * RATE;
const BLOCK: usize = RATE / 50;

// Combine four masks before branching. The tail can end on any sample.
pub(crate) fn finite(values: &[f32]) -> bool {
    let (groups, tail) = values.as_chunks::<16>();
    groups.iter().all(|group| {
        let vectors = group.as_chunks::<4>().0;
        let mask = |i: usize| f32x4::from(vectors[i]).is_finite();
        (mask(0) & mask(1) & mask(2) & mask(3)).all()
    }) && tail.iter().all(|x| x.is_finite())
}

// Each SIMD lane accumulates one independent 20 ms block. Preserving the
// order of the sum matters when two candidate pauses are almost tied.
fn block_power(blocks: &[[f32; BLOCK]]) -> Vec<f32> {
    let (groups, tail) = blocks.as_chunks::<4>();
    let mut power = Vec::with_capacity(blocks.len());
    for group in groups {
        let mut sum = f32x4::ZERO;
        for i in 0..BLOCK / 4 {
            let row = |n: usize| f32x4::from(group[n].as_chunks::<4>().0[i]);
            for v in f32x4::transpose([row(0), row(1), row(2), row(3)]) {
                sum += v * v;
            }
        }
        power.extend(sum.to_array());
    }
    power.extend(
        tail.iter()
            .map(|block| block.iter().map(|x| x * x).sum::<f32>()),
    );
    power
}

pub fn cut(pcm: &[f32], remaining: usize) -> Result<usize, &'static str> {
    Boundary::STANDARD.cut(pcm, remaining)
}

/// Only the recognizer's private copy of a finished window is eligible.
/// Below -36 dBFS RMS, aim for -24 dBFS while leaving room for transients.
pub(crate) fn lift_quiet_speech(pcm: &mut [f32]) {
    const QUIET_POWER: f32 = 0.000_251_188_64; // 10^(-36/10)
    const TARGET: f32 = 0.063_095_73; // 10^(-24/20)
    let (blocks, tail) = pcm.as_chunks::<BLOCK>();
    let energy = block_power(blocks);
    let power =
        (energy.iter().sum::<f32>() + tail.iter().map(|s| s * s).sum::<f32>()) / pcm.len() as f32;
    if !(0. < power && power < QUIET_POWER) {
        return;
    }
    // Avoid lifting steady background noise. At least 10% of the 20 ms
    // blocks must have an RMS below one fifth of the window RMS.
    let floor = power * BLOCK as f32 / 25.;
    if energy.iter().filter(|&&e| e < floor).count() * 10 < blocks.len() {
        return;
    }
    let peak = pcm.iter().fold(0_f32, |v, s| v.max(s.abs()));
    let gain = (TARGET / power.sqrt()).min(0.95 / peak).min(25.);
    if gain > 1. {
        for sample in pcm {
            *sample *= gain;
        }
    }
}

/// Half-width of the energy window, in 20 ms blocks.
#[derive(Clone, Copy)]
pub(crate) struct Boundary(usize);

impl Boundary {
    pub(crate) const STANDARD: Self = Self(3);

    pub(crate) fn for_language(language: &str) -> Self {
        // On Russian and Ukrainian speech, short gaps within words are
        // easier to disambiguate with 100 ms of context on each side.
        if language.eq_ignore_ascii_case("ru") || language.eq_ignore_ascii_case("uk") {
            Self(5)
        } else {
            Self::STANDARD
        }
    }

    pub(crate) fn cut(self, pcm: &[f32], remaining: usize) -> Result<usize, &'static str> {
        let radius = self.0;
        let needed = remaining.min(WINDOW + radius * BLOCK);
        if pcm.len() < needed || remaining < MIN_SAMPLES {
            return Err("At least 160 ms of mono audio at 16 kHz is required");
        }
        if !finite(&pcm[..needed]) {
            return Err("Non-finite audio samples");
        }
        if remaining <= WINDOW {
            return Ok(remaining);
        }
        let start = (WINDOW / BLOCK) * 63 / 100;
        let stop = (WINDOW / BLOCK).min((remaining - 2 * RATE) / BLOCK);
        let range = &pcm[(start - radius) * BLOCK..(stop + radius) * BLOCK];
        let offset = block_power(range.as_chunks::<BLOCK>().0)
            .windows(2 * radius)
            .map(|w| w.iter().copied().map(f64::from).sum::<f64>())
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        Ok((start + offset) * BLOCK)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refinement_lifts_quiet_windows_without_clipping_or_attenuation() {
        let mut quiet = [0.; MIN_SAMPLES];
        for pair in quiet[..MIN_SAMPLES / 2].as_chunks_mut::<2>().0 {
            *pair = [0.01, -0.01];
        }
        lift_quiet_speech(&mut quiet);
        let rms = quiet[0] / 2_f32.sqrt();
        assert!((rms - 10_f32.powf(-24. / 20.)).abs() < 1e-7);
        assert_eq!(quiet[0], -quiet[1]);

        let mut transient = [0.001; 4096];
        transient[320] = -0.5;
        lift_quiet_speech(&mut transient);
        assert_eq!(transient[320], -0.95);
        assert!((transient[0] - 0.0019).abs() < 1e-8);

        let mut faint = [0.; MIN_SAMPLES];
        faint[1] = 0.00001;
        faint[2] = -0.00002;
        lift_quiet_speech(&mut faint);
        assert_eq!(faint[0], 0.);
        assert_eq!(faint[2], -0.00002 * 25.);

        // An ordinarily recorded passage just below the target level
        // should also keep its features exactly.
        for mut samples in [[0.; 4096], [0.05; 4096], [0.125; 4096], transient] {
            let original = samples;
            lift_quiet_speech(&mut samples);
            assert_eq!(samples, original);
        }
    }

    #[test]
    fn refinement_leaves_a_steady_noise_floor_alone() {
        let mut noise = [0.005; BLOCK * 20];
        for s in noise.iter_mut().step_by(2) {
            *s = -0.005;
        }
        // A single isolated silent frame is not enough to indicate a pause.
        noise[..BLOCK].fill(0.);
        let original = noise;
        lift_quiet_speech(&mut noise);
        assert_eq!(noise, original);
    }

    #[test]
    fn rejects_non_finite_samples_in_any_lane_or_tail() {
        let mut x = [f32::MAX; 43];
        assert!(finite(&x));
        for i in 0..x.len() {
            for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                x[i] = v;
                assert!(!finite(&x));
            }
            x[i] = -f32::MAX;
        }
        assert!(finite(&x));
    }

    #[test]
    fn every_block_keeps_the_scalar_order_of_addition() {
        let mut blocks = [[0.0; BLOCK]; 11];
        let mut state = 37u32;
        for x in blocks.as_flattened_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *x = (state as i32 as f32) / (i32::MAX as f32);
        }
        let expected: Vec<f32> = blocks
            .iter()
            .map(|block| block.iter().map(|x| x * x).sum())
            .collect();
        for n in 1..=blocks.len() {
            assert_eq!(block_power(&blocks[..n]), expected[..n]);
        }
    }

    #[test]
    fn a_breath_between_words_beats_a_brief_gap_inside_a_word() {
        let mut pcm = vec![1.0; 18 * RATE];
        // Only the second pause has a full 100 ms of quiet on both sides.
        pcm[11 * RATE..11 * RATE + 6 * BLOCK].fill(0.0);
        pcm[14 * RATE..14 * RATE + 10 * BLOCK].fill(0.01);
        let short = 11 * RATE + 3 * BLOCK;
        let sustained = 14 * RATE + 5 * BLOCK;
        assert_eq!(cut(&pcm, pcm.len()), Ok(short));
        for language in ["en", "fr", "de", "ja"] {
            assert_eq!(
                Boundary::for_language(language).cut(&pcm, pcm.len()),
                Ok(short)
            );
        }
        for language in ["ru", "UK"] {
            let boundary = Boundary::for_language(language);
            assert_eq!(boundary.cut(&pcm, pcm.len()), Ok(sustained));
            assert_eq!(boundary.cut(&pcm[..WINDOW], WINDOW), Ok(WINDOW));
            assert_eq!(boundary.cut(&pcm, WINDOW + 1), Ok(11 * RATE + BLOCK));
            assert!(boundary.cut(&pcm[..WINDOW], pcm.len()).is_err());
        }
    }

    #[test]
    fn windows_cover_every_sample() {
        for len in [MIN_SAMPLES, WINDOW, WINDOW + 1, WINDOW * 5 + 253] {
            for boundary in [Boundary::STANDARD, Boundary::for_language("ru")] {
                let pcm = vec![0.25; WINDOW + boundary.0 * BLOCK];
                let mut pos = 0;
                while pos < len {
                    let n = boundary.cut(&pcm, len - pos).unwrap();
                    assert!((MIN_SAMPLES..=WINDOW).contains(&n));
                    pos += n;
                    assert!(pos == len || len - pos >= 2 * RATE);
                }
                assert_eq!(pos, len);
            }
        }
    }

    #[test]
    fn cuts_in_a_pause_and_rejects_invalid_audio() {
        let mut x = vec![1.0; 18 * RATE];
        x[12 * RATE..13 * RATE].fill(0.0);
        assert_eq!(cut(&x, x.len()), Ok(12 * RATE + 3 * BLOCK));
        assert!(cut(&x, MIN_SAMPLES - 1).is_err());
        x[10] = f32::NAN;
        assert!(cut(&x, x.len()).is_err());
        assert!(cut(&x[..200], x.len()).is_err());
    }
}
