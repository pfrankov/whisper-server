use super::words::{Casing, units};
use super::*;

fn reading(text: &str, start: f64) -> Reading {
    let words = units(text)
        .into_iter()
        .enumerate()
        .map(|(i, (from, label))| {
            let onset = start + i as f64 / 5.;
            Word {
                from,
                to: from + label.len(),
                start: onset,
                end: onset + 0.18,
                margin: 6.,
                key: Casing::default().key(label),
                corrected: false,
                weak: (0, 1),
            }
        })
        .collect();
    Reading {
        text: text.into(),
        words,
    }
}

#[test]
fn shifts_across_a_cut_cannot_duplicate_two_missing_words() {
    let spans = [
        Span { from: 0, to: RATE },
        Span {
            from: RATE,
            to: RATE * 2,
        },
    ];
    let old = [reading("hear one two", 0.4), reading("three four", 1.1)];
    let next = reading("hear one two three four", 0.84);
    let rows = align::align(
        "en",
        &old,
        &spans,
        &[next],
        &[Span {
            from: 0,
            to: 2 * RATE,
        }],
    );
    assert_eq!(rows[0].text, "hear one two");
    assert_eq!(rows[1].text, "three four");
    for (i, row) in rows.iter().enumerate() {
        assert!(
            row.words.iter().all(|w| w.start >= spans[i].start()
                && w.start <= w.end
                && w.end <= spans[i].end())
        );
        for w in &row.words {
            assert_eq!(w.key, row.text[w.from..w.to]);
        }
    }
}

#[test]
fn review_protects_repetitions_and_boundaries_of_numbers() {
    let spans = [
        Span { from: 0, to: RATE },
        Span {
            from: RATE,
            to: RATE * 2,
        },
    ];
    let old = [reading("go go", 0.55), reading("go go", 1.1)];
    let next = reading("go go go go", 0.61);
    let rows = align::align(
        "en",
        &old,
        &spans,
        &[next],
        &[Span {
            from: 0,
            to: 2 * RATE,
        }],
    );
    assert_eq!(
        rows.iter().map(|x| x.text.as_str()).collect::<Vec<_>>(),
        ["go go", "go go"]
    );
    let draft = [reading("meet", 0.5), reading("12/04 today", 1.1)];
    let source = reading("meet 12/04 today", 0.63);
    let rows = align::align(
        "en",
        &draft,
        &spans,
        &[source],
        &[Span {
            from: 0,
            to: 2 * RATE,
        }],
    );
    assert!(rows.iter().any(|r| r.text.contains("12/04")));
}

#[test]
fn check_only_disputed_cuts_and_bound_the_queue() {
    let grid: Vec<_> = (0..12)
        .map(|i| Span {
            from: i * 2 * RATE,
            to: (i + 1) * 2 * RATE,
        })
        .collect();
    let pcm = vec![0.; grid.last().unwrap().to];
    let source = Audio::from_samples(&pcm).unwrap();
    let draft = vec![reading("no change", 0.); 12];
    let check = |rows: &[Reading]| {
        boundary::clips(
            "en",
            &source,
            &grid,
            &draft,
            rows,
            0..grid.len(),
            boundary::budget(grid.len()),
        )
        .unwrap()
        .0
    };
    assert!(check(&draft).is_empty());
    let mut weak = draft.clone();
    for row in &mut weak {
        row.words[0].margin = 0.25;
    }
    assert_eq!(check(&weak), [0, 1, 2]);
    weak[1].words[0].corrected = true;
    assert_eq!(check(&weak), [2, 3, 4]);
}

#[test]
fn boundary_repair_requires_matching_context_and_independent_evidence() {
    let left = reading("she saw a moon", 0.);
    let right = reading("light against the sky", 0.8);
    let grid = [
        Span { from: 0, to: 12800 },
        Span {
            from: 12800,
            to: 25600,
        },
        Span {
            from: 25600,
            to: 64000,
        },
    ];
    let candidate = reading("she saw a moonlight against the sky", 0.);
    let repair = |evidence: &str, extra: f64, terms: &str| {
        let mut rows = [left.clone(), right.clone(), reading(evidence, 1.8)];
        let mut clip = candidate.clone();
        for w in &mut clip.words {
            w.start += extra;
            w.end += extra;
        }
        boundary::repair("xx", &grid, &mut rows, &[0], &[clip], terms);
        for row in &rows {
            for word in &row.words {
                assert_eq!(word.key, row.text[word.from..word.to]);
            }
        }
        format!("{} {}", rows[0].text, rows[1].text)
    };
    let prior = "she saw a moon light against the sky";
    assert_eq!(repair("moonlight", 0., ""), prior);
    assert_eq!(repair("moonlight moonlight", 2., ""), prior);
    assert_eq!(repair("moonlight moonlight", 0., "moon"), prior);
    assert_eq!(repair("moonlight moonlight", 0., ""), candidate.text);
}

#[test]
fn a_recording_can_corroborate_a_name_but_not_propagate_a_guess() {
    let named = |count: usize, weak: usize, terms: &str| {
        let mut rows = vec![reading("visit Stonabridge first", 0.)];
        rows[0].words[1].margin = 0.25;
        rows[0].words[1].weak = (weak, weak + 1);
        rows.extend((1..=count).map(|i| reading("near Stonebridge today", i as f64 * 2.)));
        let rank = Ranker::new("en", terms);
        spelling::correct(&mut rows, &rank, 0);
        rows.remove(0)
    };
    let first = named(3, 4, "");
    assert_eq!(first.text, "visit Stonebridge first");
    assert!(first.words[1].corrected);
    assert_eq!(named(2, 4, "").text, "visit Stonabridge first");
    assert_eq!(named(3, 6, "").text, "visit Stonabridge first");
    assert_eq!(named(3, 4, "Stonabridge").text, "visit Stonabridge first");
    for (sentence, margin, expected) in [
        ("visit Stunabridge first", 0.5, "visit Stonebridge first"),
        ("visit Stunabridge first", 4., "visit Stunabridge first"),
        ("visit Stunabridge again", 0.5, "visit Stunabridge again"),
    ] {
        let mut next = reading(sentence, 0.01);
        next.words[1].margin = margin;
        spelling::preserve(&first, &mut next, &Ranker::new("en", ""));
        assert_eq!(next.text, expected);
    }
}

#[test]
fn mel_reuse_matches_fresh_frames_at_both_old_and_new_edges() {
    let bank = Fbank::new();
    let pcm: Vec<_> = (0..60_057)
        .map(|i| ((i * 179) % 113) as f32 / 107. - 0.5)
        .collect();
    let saved = vec![
        (0, bank.features(&pcm[..16000])),
        (16000, bank.features(&pcm[16000..40960])),
    ];
    for (a, b) in [
        (0, 16000),
        (0, 20037),
        (320, 45385),
        (16000, 34000),
        (16320, 40960),
        (4417, 29349),
        (40960, 60057),
    ] {
        let src = &pcm[a..b];
        assert_eq!(bank.recut(src, a, &saved), bank.features(src), "{a}..{b}");
    }
}

#[test]
fn weak_gain_and_invalid_input_must_not_reuse_other_frames() {
    let bank = Fbank::new();
    let mut pcm = vec![0.0001; RATE];
    pcm[RATE / 3..RATE / 2].fill(0.003);
    let cached = vec![(0, bank.features(&pcm))];
    let frames = Audio::from_samples(&pcm)
        .unwrap()
        .features(&bank, &[Span { from: 0, to: RATE }], Mode::Review, &cached)
        .unwrap();
    audio::lift_quiet_speech(&mut pcm);
    assert_ne!(cached[0].1, frames[0]);
    assert_eq!(bank.features(&pcm), frames[0]);
    pcm[0] = f32::NAN;
    assert!(
        Audio::from_samples(&pcm)
            .unwrap()
            .windows(Boundary::STANDARD, usize::MAX)
            .is_err()
    );
    assert!(
        Audio::from_samples(&[])
            .unwrap()
            .windows(Boundary::STANDARD, usize::MAX)
            .is_err()
    );
}

#[test]
fn share_only_identical_windows_without_review_gain() {
    let mut samples = vec![0.25; RATE * 4];
    samples[RATE..RATE * 2].fill(0.001);
    samples[RATE..RATE + RATE / 3].fill(0.);
    let audio = Audio::from_samples(&samples).unwrap();
    let normal = Span { from: 0, to: RATE };
    let quiet = Span {
        from: RATE,
        to: RATE * 2,
    };
    let whole = Span {
        from: RATE * 2,
        to: RATE * 4,
    };
    let left = Span {
        from: RATE * 2,
        to: RATE * 3,
    };
    let right = Span {
        from: RATE * 3,
        to: RATE * 4,
    };
    let jobs = Schedule::new(
        &audio,
        &[normal, quiet, whole],
        &[normal, quiet, left, right],
    )
    .unwrap();
    assert_eq!(jobs.shared, [normal]);
    assert_eq!(jobs.draft, [quiet, whole]);
    assert_eq!(jobs.review, [quiet, left, right]);
}

#[test]
fn restore_recording_order_and_utf8_timing_before_ranking() {
    let first = Span { from: 0, to: RATE };
    let next = Span {
        from: RATE,
        to: RATE * 2,
    };
    let decoded = |text: &str| {
        let n = text.encode_utf16().count();
        Decoded {
            text: text.into(),
            frames: vec![9; n],
            margins: vec![72; n],
            ..Default::default()
        }
    };
    let mut rank = Ranker::new("ru", "");
    let rows = ranked(
        &[first, next],
        &[next],
        vec![decoded("позже.")],
        &[first],
        vec![decoded("раньше,")],
        &mut rank,
    )
    .unwrap();
    for ((span, row), word) in [first, next].into_iter().zip(rows).zip(["раньше", "позже"])
    {
        let segment = span.segment(row).unwrap();
        assert_eq!(segment.words.len(), 1);
        let w = &segment.words[0];
        assert_eq!(&segment.text[w.from..w.to], word);
        assert!(span.start() <= w.start && w.start <= w.end && w.end <= span.end());
    }
    assert!(ranked(&[first], &[], vec![], &[], vec![], &mut rank).is_err());
}

#[test]
fn streaming_commits_keep_the_file_cut_and_cover_the_tail() {
    let samples = vec![0.; 73 * RATE];
    let cut = Boundary::for_language("ru").file();
    let grid = Audio::from_samples(&samples)
        .unwrap()
        .windows(cut, usize::MAX)
        .unwrap();
    let mut at = 0;
    for span in grid {
        let group = Audio::from_samples(&samples[at..])
            .unwrap()
            .windows(cut, 1)
            .unwrap();
        assert_eq!(group.len(), 1);
        assert_eq!(span.from, at);
        at += group[0].to;
        assert_eq!(at, span.to);
    }
    assert_eq!(at, samples.len());
}

#[test]
fn no_space_inserted_between_adjacent_unspaced_review_rows() {
    let grid = [Span {
        from: 0,
        to: 2 * RATE,
    }];
    let cuts = [
        Span { from: 0, to: RATE },
        Span {
            from: RATE,
            to: 2 * RATE,
        },
    ];
    for (language, a, b) in [
        ("ZH-Hant", "𠀀", "你好"),
        ("km", "សួស្តី", "លោក"),
        ("my", "မင်္ဂလာ", "ပါ"),
        ("lo", "ສະບາຍ", "ດີ"),
    ] {
        let rows = align::align(
            language,
            &[Reading::default()],
            &grid,
            &[reading(a, 0.), reading(b, 1.)],
            &cuts,
        );
        assert_eq!(rows[0].text, format!("{a}{b}"));
        for w in &rows[0].words {
            assert!(rows[0].text.get(w.from..w.to).is_some());
        }
    }
    let rows = align::align(
        "en",
        &[Reading::default()],
        &grid,
        &[reading("hello", 0.), reading("world", 1.)],
        &cuts,
    );
    assert_eq!(rows[0].text, "hello world");
}

#[test]
fn mixed_mode_does_not_take_speech_after_the_language_probe() {
    let pcm = vec![0.1; 19 * RATE];
    let mixed = Timeline::new(&pcm, "en", Delivery::Language, Profile::Quality).unwrap();
    assert_eq!(mixed.first.len(), 1);
    assert!(mixed.first[0].to <= audio::WINDOW);
    let fixed = Timeline::new(&pcm, "en", Delivery::File, Profile::Quality).unwrap();
    assert_eq!(fixed.first[0].to, pcm.len());
}

#[test]
fn streaming_uses_both_file_grids_and_keeps_lookahead_across_commits() {
    let pcm = vec![0.; 1150 * RATE];
    let file = Timeline::new(&pcm, "en", Delivery::File, Profile::Quality).unwrap();
    let mut stream = Timeline::new(&pcm, "en", Delivery::Stream, Profile::Quality).unwrap();
    assert_eq!(stream.first, file.first);
    assert_eq!(stream.review, file.review);
    let mut previous = (0, 0);
    while stream.committed < stream.first.len() {
        let step = stream.step(Delivery::Stream, false);
        assert!(
            step.stop > stream.committed && step.first >= previous.0 && step.review >= previous.1
        );
        let neighbour = &stream.first[step.stop.min(stream.first.len() - 1)];
        assert!(stream.review[step.review - 1].to >= neighbour.to);
        assert!(stream.first[step.first - 1].to >= stream.review[step.review - 1].to);
        stream.committed = step.stop;
        previous = (step.first, step.review);
    }
    assert_eq!(previous, (file.first.len(), file.review.len()));
}

#[test]
fn fast_cuda_stream_commits_complete_file_batches() {
    let pcm = vec![0.1; RATE * 20];
    let mut stream = Timeline::new(&pcm, "ru", Delivery::Stream, Profile::Fast).unwrap();
    assert!(stream.review.is_empty());
    stream.first.resize(CUDA_BATCH * 2 + 5, stream.first[0]);
    assert_eq!(stream.step(Delivery::File, true).stop, stream.first.len());
    assert_eq!(stream.step(Delivery::Stream, false).stop, 1);
    for expected in [CUDA_BATCH, CUDA_BATCH * 2, CUDA_BATCH * 2 + 5] {
        let step = stream.step(Delivery::Stream, true);
        assert_eq!(
            (step.stop, step.first, step.review),
            (expected, expected, 0)
        );
        stream.committed = step.stop;
    }
}

#[test]
fn late_evidence_never_rewrites_a_committed_name_or_reopens_its_seam() {
    let mut rows = vec![reading("visit Stonabridge first", 0.)];
    rows[0].words[1].margin = 0.25;
    rows[0].words[1].weak = (4, 5);
    rows.extend((1..=3).map(|i| reading("near Stonebridge today", i as f64 * 2.)));
    let rank = Ranker::new("en", "");
    spelling::correct(&mut rows, &rank, 1);
    assert_eq!(rows[0].text, "visit Stonabridge first");
    spelling::correct(&mut rows, &rank, 0);
    assert_eq!(rows[0].text, "visit Stonebridge first");

    let audio = vec![0.; 8 * RATE];
    let pcm = Audio::from_samples(&audio).unwrap();
    let grid = (0..4)
        .map(|i| Span {
            from: i * RATE * 2,
            to: (i + 1) * RATE * 2,
        })
        .collect::<Vec<_>>();
    let mut draft = vec![
        reading("she saw a zorb", 0.),
        reading("glint against the sky", 2.),
        reading("a zorbglint", 4.),
        reading("a zorbglint", 6.),
    ];
    draft[1].words[0].margin = 0.25;
    let jobs = |range| {
        boundary::clips("en", &pcm, &grid, &draft, &draft, range, 96)
            .unwrap()
            .0
    };
    assert_eq!(jobs(0..1), [0]);
    assert!(!jobs(1..4).contains(&0));
}

#[test]
fn compact_frames_cover_the_entire_window_and_preserve_silence() {
    let bank = Fbank::new();
    for n in [audio::MIN_SAMPLES, 2561, 5441, RATE + 1, audio::FILE_WINDOW] {
        let pcm = vec![0.; n];
        let audio = Audio::from_samples(&pcm).unwrap();
        let rows = audio
            .features(&bank, &[Span { from: 0, to: n }], Mode::Compact, &[])
            .unwrap();
        let frames = Fbank::compact_frames(n);
        assert_eq!(frames, n.div_ceil(320).max(16));
        assert_eq!(rows[0].len(), frames * 80);
        assert!(rows[0].iter().all(|&x| x == f32::EPSILON.ln()));
        for sample in [0, n - 1] {
            let mut active = pcm.clone();
            active[sample] = 1.;
            let features = bank.compact(&active);
            assert!(features.iter().all(|v| v.is_finite()));
            assert!(features.iter().any(|&v| v > f32::EPSILON.ln()));
        }
    }
}

#[test]
fn fast_stream_progress_counts_only_committed_rows() {
    let audio = vec![0.; 42 * RATE];
    let mut stream = Timeline::new(&audio, "en", Delivery::Stream, Profile::Fast).unwrap();
    assert_eq!(stream.processed(), 0);
    stream.committed = stream.step(Delivery::Stream, false).stop;
    assert_eq!(stream.processed(), 2 * stream.first[0].to);
    assert_eq!(
        stream.step(Delivery::Stream, false).stop,
        stream.first.len()
    );
    assert!(stream.draft_rows.is_empty());
}

#[test]
fn parallel_energy_matches_each_original_block_including_the_last_short_group() {
    let pcm: Vec<_> = (0..120 * RATE + audio::BLOCK * 11 + 33)
        .map(|x| ((x % 97) as f32 - 37.) * 0.001)
        .collect();
    let parallel = Audio::from_samples(&pcm).unwrap();
    assert_eq!(
        &*parallel.power,
        audio::block_power(pcm.as_chunks::<{ audio::BLOCK }>().0)
    );
}

#[cfg(all(feature = "gpu", any(target_os = "windows", target_os = "linux")))]
#[test]
#[ignore = "requires CUDA and TINYASR_CHECKPOINT pointing to en-ru-uk.tzf"]
fn cuda_fast_completes_constant_and_nonconstant_silence() {
    let weights = std::fs::read(std::env::var_os("TINYASR_CHECKPOINT").unwrap()).unwrap();
    let mut engine = Engine::with_profile(&weights, "ru", "cuda", Profile::Fast).unwrap();
    for pcm in [
        vec![0.; RATE],
        vec![0.25; RATE],
        [-1e-9, 1e-9].repeat(RATE * 12 + 1),
    ] {
        engine.begin("").unwrap();
        let (n, rows) = engine
            .next_with(&pcm, Delivery::File, usize::MAX, |_| None, |_| false)
            .unwrap();
        assert_eq!(n, pcm.len());
        assert!(rows.is_empty());
        assert!(engine.device_time().is_none());
    }
}
