//! Use a low-energy boundary near the end of each window. The next window
//! starts at precisely that sample. Even the last window has enough context.
use wide::f32x4;

pub const RATE: usize = 16_000;
pub const MIN_SAMPLES: usize = 2_560;
/// Maximum input of the single-window API.
pub const WINDOW: usize = 16 * RATE;
pub(crate) const FILE_WINDOW: usize = 20 * RATE;
const JOINED_DRAFT: usize = 14 * RATE;
pub(crate) const REVIEW_WINDOW: usize = 24 * RATE;
pub(crate) const MAX_WINDOW: usize = REVIEW_WINDOW;
pub(crate) const BLOCK: usize = RATE / 50;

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
pub(crate) fn block_power(blocks: &[[f32; BLOCK]]) -> Vec<f32> {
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
#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) fn lift_quiet_speech(pcm: &mut [f32]) {
    if let Some(gain) = quiet_gain(pcm) {
        for sample in pcm {
            *sample *= gain;
        }
    }
}

#[cfg(any(test, target_arch = "wasm32"))]
pub(crate) fn quiet_gain(pcm: &[f32]) -> Option<f32> {
    let blocks = pcm.as_chunks::<BLOCK>().0;
    quiet_gain_from(pcm, &block_power(blocks))
}

pub(crate) fn quiet_gain_from(pcm: &[f32], energy: &[f32]) -> Option<f32> {
    const QUIET_POWER: f32 = 0.000_251_188_64; // 10^(-36/10)
    const TARGET: f32 = 0.063_095_73; // 10^(-24/20)
    let (blocks, tail) = pcm.as_chunks::<BLOCK>();
    debug_assert_eq!(blocks.len(), energy.len());
    let power =
        (energy.iter().sum::<f32>() + tail.iter().map(|s| s * s).sum::<f32>()) / pcm.len() as f32;
    if !(0. < power && power < QUIET_POWER) {
        return None;
    }
    // Avoid lifting steady background noise. At least 10% of the 20 ms
    // blocks must have an RMS below one fifth of the window RMS.
    let floor = power * BLOCK as f32 / 25.;
    if energy.iter().filter(|&&e| e < floor).count() * 10 < blocks.len() {
        return None;
    }
    let peak = pcm.iter().fold(0_f32, |v, s| v.max(s.abs()));
    let gain = (TARGET / power.sqrt()).min(0.95 / peak).min(25.);
    (gain > 1.).then_some(gain)
}

#[derive(Clone, Copy)]
pub(crate) struct Boundary {
    /// Half-width of the energy window, in 20 ms blocks.
    radius: usize,
    pub(crate) limit: usize,
}

impl Boundary {
    pub(crate) const STANDARD: Self = Self {
        radius: 3,
        limit: WINDOW,
    };

    pub(crate) fn for_language(language: &str) -> Self {
        // On Russian and Ukrainian speech, short gaps within words are
        // easier to disambiguate with 100 ms of context on each side.
        if language.eq_ignore_ascii_case("ru") || language.eq_ignore_ascii_case("uk") {
            Self {
                radius: 5,
                ..Self::STANDARD
            }
        } else {
            Self::STANDARD
        }
    }

    pub(crate) fn file(self) -> Self {
        Self {
            limit: FILE_WINDOW,
            ..self
        }
    }

    #[cfg(any(target_arch = "wasm32", test))]
    pub(crate) fn draft(self, available: usize) -> Self {
        Self {
            limit: if available >= JOINED_DRAFT + 2 * RATE {
                JOINED_DRAFT
            } else {
                6 * RATE
            },
            ..self
        }
    }

    pub(crate) fn cut(self, pcm: &[f32], remaining: usize) -> Result<usize, &'static str> {
        self.cut_near_turns(pcm, remaining, 0, &[])
    }

    pub(crate) fn cut_near_turns(
        self,
        pcm: &[f32],
        remaining: usize,
        read: u64,
        turns: &[[u32; 2]],
    ) -> Result<usize, &'static str> {
        let needed = self.lookahead(remaining);
        if pcm.len() < needed || remaining < MIN_SAMPLES {
            return Err("At least 160 ms of mono audio at 16 kHz is required");
        }
        if !finite(&pcm[..needed]) {
            return Err("Non-finite audio samples");
        }
        self.select(remaining, read, turns, |range| {
            std::borrow::Cow::Owned(block_power(&pcm.as_chunks::<BLOCK>().0[range]))
        })
    }

    pub(crate) fn lookahead(self, remaining: usize) -> usize {
        remaining.min(self.limit + self.radius * BLOCK)
    }

    /// File recognition prepares the same 20 ms powers for both independent grids.
    pub(crate) fn cut_from(self, remaining: usize, energy: &[f32]) -> Result<usize, &'static str> {
        self.select(remaining, 0, &[], |range| {
            std::borrow::Cow::Borrowed(&energy[range])
        })
    }

    fn select<'a>(
        self,
        remaining: usize,
        read: u64,
        turns: &[[u32; 2]],
        energy: impl FnOnce(std::ops::Range<usize>) -> std::borrow::Cow<'a, [f32]>,
    ) -> Result<usize, &'static str> {
        if remaining < MIN_SAMPLES {
            return Err("At least 160 ms of mono audio at 16 kHz is required");
        }
        if remaining <= self.limit {
            return Ok(remaining);
        }
        let radius = self.radius;
        let start = if matches!(self.limit, FILE_WINDOW | JOINED_DRAFT) {
            10 * RATE / BLOCK
        } else {
            self.limit.min(WINDOW) / BLOCK * 63 / 100
        };
        let stop = (self.limit / BLOCK).min((remaining - 2 * RATE) / BLOCK);
        let powers = energy(start - radius..stop + radius);
        let candidates = powers
            .windows(2 * radius)
            .map(|w| w.iter().copied().map(f64::from).sum::<f64>())
            .enumerate();
        let (offset, quiet) = candidates
            .clone()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        // A flat minimum within one pause is a single acoustic choice.
        // When distinct silent pauses tie, prefer a whole encoder step
        // inside the first pause, never moving more than one energy block.
        let at = start + offset;
        if self.limit == FILE_WINDOW && quiet == 0. && at % 2 == 1 {
            let pauses = &powers[offset..];
            if pauses.get(2 * radius) == Some(&0.)
                && pauses
                    .split(|&p| p > 0.)
                    .skip(1)
                    .any(|run| run.len() >= 2 * radius)
            {
                return Ok((at + 1) * BLOCK);
            }
        }
        if !turns.is_empty() {
            // Turn times are approximate. Only prefer a change of voice if
            // the PCM confirms a pause within 6 dB of the quietest trough.
            let base = read / BLOCK as u64 + start as u64;
            let mut i = turns.partition_point(|pair| u64::from(pair[1]) < base);
            let floor = (2 * radius * BLOCK) as f64 * 1e-6;
            let threshold = (quiet * 4.).max(floor);
            if let Some((near, _)) = candidates
                .filter(|&(n, energy)| {
                    let at = base + n as u64;
                    while i < turns.len() && u64::from(turns[i][1]) < at {
                        i += 1;
                    }
                    i < turns.len() && u64::from(turns[i][0]) <= at && energy <= threshold
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
            {
                return Ok((start + near) * BLOCK);
            }
        }
        Ok(at * BLOCK)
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
                let pcm = vec![0.25; WINDOW + boundary.radius * BLOCK];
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
    fn web_file_and_microphone_share_the_commit_clock() {
        let native = Boundary::for_language("ru");
        let file = native.file();
        let mut pcm = vec![1.; 26 * RATE];
        pcm[10 * RATE - 5 * BLOCK..10 * RATE + 5 * BLOCK].fill(0.);
        pcm[18 * RATE..19 * RATE].fill(0.01);
        assert_eq!(file.cut(&pcm, pcm.len()), Ok(10 * RATE));
        assert_eq!(
            native.cut(&pcm, pcm.len()),
            Ok(WINDOW / BLOCK * 63 / 100 * BLOCK)
        );
        pcm[9 * RATE..11 * RATE].fill(1.);
        assert_eq!(file.cut(&pcm, pcm.len()), Ok(18 * RATE + 5 * BLOCK));
        assert_eq!(file.cut(&pcm, 20 * RATE), Ok(20 * RATE));
        assert!(file.cut(&pcm, 20 * RATE + 1).unwrap() <= 18 * RATE);
        assert_eq!(native.draft(8 * RATE).cut(&pcm, 8 * RATE), Ok(189 * BLOCK));
        assert_eq!(native.draft(16 * RATE).cut(&pcm, 16 * RATE), Ok(10 * RATE));
        assert_eq!(file.cut(&pcm, 8 * RATE), Ok(8 * RATE));
    }

    #[test]
    fn only_distinct_silent_pauses_can_move_a_cut_to_a_whole_encoder_step() {
        for lang in ["ru", "en"] {
            let native = Boundary::for_language(lang);
            let file = native.file();
            let mut pcm = vec![0.25; 22 * RATE];
            let first = 11 * RATE + BLOCK;
            let start = first - native.radius * BLOCK;
            // A single flat pause stays on its first minimum, even if
            // several consecutive windows have exactly zero energy.
            pcm[start..start + 13 * BLOCK].fill(0.);
            assert_eq!(file.cut(&pcm, pcm.len()), Ok(first));
            pcm[16 * RATE..16 * RATE + 2 * native.radius * BLOCK].fill(0.);
            assert_eq!(file.cut(&pcm, pcm.len()), Ok(first + BLOCK));
            assert_eq!(native.draft(16 * RATE).cut(&pcm, 16 * RATE), Ok(first));
            assert_eq!(native.cut(&pcm, pcm.len()), Ok(first));
            // Never step outside the minimum just to align a frame.
            pcm[start + 2 * native.radius * BLOCK..start + 13 * BLOCK].fill(0.25);
            assert_eq!(file.cut(&pcm, pcm.len()), Ok(first));
            pcm[start..start + 13 * BLOCK].fill(0.0001);
            pcm[16 * RATE..16 * RATE + 2 * native.radius * BLOCK].fill(0.0001);
            assert_eq!(file.cut(&pcm, pcm.len()), Ok(first));
            // A pause clipped by the last allowed cut must stay in bounds.
            pcm.fill(0.25);
            let final_cut = FILE_WINDOW - BLOCK;
            pcm[final_cut - native.radius * BLOCK..].fill(0.);
            assert!(file.cut(&pcm, pcm.len()).unwrap() <= FILE_WINDOW);
        }
    }

    #[test]
    fn one_silence_keeps_the_same_first_and_second_cut_in_a_long_take() {
        let mut pcm = vec![0.2; RATE * 40 + RATE / 5];
        for start in [13400, 26800] {
            pcm[start * 16..(start + 260) * 16].fill(0.);
        }
        let window = Boundary::for_language("ru").file();
        let first = window.cut(&pcm, 22 * RATE).unwrap();
        let second = window.cut(&pcm[first..], 22 * RATE).unwrap();
        assert_eq!([first, first + second], [13500 * 16, 26900 * 16]);
    }

    #[test]
    fn speaker_changes_only_steer_review_toward_another_quiet_interval() {
        let review = Boundary {
            limit: REVIEW_WINDOW,
            ..Boundary::STANDARD
        };
        let mut pcm = vec![0.2; 27 * RATE];
        pcm[12 * RATE..13 * RATE].fill(0.001);
        pcm[22 * RATE..23 * RATE].fill(0.0015);
        let first = 12 * RATE + 3 * BLOCK;
        let read = (14 * RATE) as u64;
        assert_eq!(review.cut(&pcm, pcm.len()), Ok(first));
        assert_eq!(
            review.cut_near_turns(&pcm, pcm.len(), read, &[[60, 85], [1800, 1850]]),
            Ok(22 * RATE + 3 * BLOCK)
        );
        assert_eq!(
            review.cut_near_turns(&pcm, pcm.len(), read, &[[1710, 1720]]),
            Ok(first)
        );
        assert_eq!(review.cut(&pcm, REVIEW_WINDOW), Ok(REVIEW_WINDOW));
        assert!(review.cut(&pcm, REVIEW_WINDOW + 1).unwrap() <= 22 * RATE);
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
