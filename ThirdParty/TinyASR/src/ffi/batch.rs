//! ABI for the native TinyASR GPU port. PCM, dictionaries and checkpoints
//! are borrowed for the duration of a single call, never retained from Swift.
use super::{Models, bytes, put, samples, text};
use core::{
    ffi::{c_char, c_void},
    ptr,
};
use flate2::read::GzDecoder;
use std::io::Read;
use tinyasr_gpu::quality::{self, Delivery, Engine, Profile};

pub struct Batch {
    engine: Engine,
    language: String,
    buffer: Vec<u8>,
}

#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_catalog() -> *const c_char {
    concat!(include_str!("../../../TinyASRGPU/checkpoint.json"), "\0")
        .as_ptr()
        .cast()
}

/// # Safety
/// Input and destination buffers are disjoint and valid for the advertised lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_unpack(
    data: *const u8,
    n: usize,
    dst: *mut u8,
    expected: usize,
) -> i32 {
    if dst.is_null() || expected == 0 || expected > 128 << 20 {
        return 0;
    }
    let Some(data) = (unsafe { bytes(data, n) }) else {
        return 0;
    };
    let out = unsafe { std::slice::from_raw_parts_mut(dst, expected) };
    let mut decoder = GzDecoder::new(data);
    i32::from(decoder.read_exact(out).is_ok() && matches!(decoder.read(&mut [0; 1]), Ok(0)))
}

/// # Safety
/// Non-null strings are NUL-terminated. The input and error buffers have asr_len and capacity bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_new(
    asr: *const u8,
    asr_len: usize,
    language: *const c_char,
    backend: *const c_char,
    profile: u32,
    error: *mut c_char,
    capacity: usize,
) -> *mut Batch {
    let (source, language, backend) =
        unsafe { (bytes(asr, asr_len), text(language), text(backend)) };
    let selected = match profile {
        0 => Ok(Profile::Quality),
        1 => Ok(Profile::Fast),
        _ => Err("Unknown TinyASR profile".to_owned()),
    };
    match selected
        .and_then(|p| Engine::with_profile(source.unwrap_or_default(), language, backend, p))
    {
        Ok(engine) => Box::into_raw(Box::new(Batch {
            engine,
            language: language.into(),
            buffer: Vec::new(),
        })),
        Err(message) => {
            if !error.is_null() && capacity > 0 {
                let n = message.len().min(capacity - 1);
                unsafe {
                    ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), n);
                    *error.add(n) = 0;
                }
            }
            ptr::null_mut()
        }
    }
}

#[repr(C)]
#[derive(Default)]
pub struct Timing {
    encoder: f64,
    greedy: f64,
    review: f64,
}

/// # Safety
/// Batch is null or a live engine with no concurrent writer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_timing(batch: *const Batch) -> Timing {
    unsafe { batch.as_ref() }
        .and_then(|b| b.engine.device_time())
        .map(|t| Timing {
            encoder: t.encoder,
            greedy: t.greedy,
            review: t.review,
        })
        .unwrap_or_default()
}

/// # Safety
/// The language is null or a NUL-terminated UTF-8 language tag.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_unspaced(language: *const c_char) -> i32 {
    i32::from(quality::unspaced(unsafe { text(language) }))
}

/// # Safety
/// The text is null or a NUL-terminated UTF-8 dictionary.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_accepts_vocabulary(terms: *const c_char) -> i32 {
    i32::from(tinyasr_gpu::accepts_vocabulary(unsafe { text(terms) }))
}

/// # Safety
/// Batch is null or an exclusively borrowed live engine; terms is null or NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_begin(
    batch: *mut Batch,
    terms: *const c_char,
    measure: i32,
) -> *const c_char {
    let Some(batch) = (unsafe { batch.as_mut() }) else {
        return c"Missing model".as_ptr();
    };
    match batch.engine.start(unsafe { text(terms) }, measure != 0) {
        Ok(()) => ptr::null(),
        Err(error) => put(&mut batch.buffer, &error),
    }
}

/// # Safety
/// Batch is null or a live engine with no concurrent mutable access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_backend(batch: *const Batch) -> *const c_char {
    let Some(batch) = (unsafe { batch.as_ref() }) else {
        return ptr::null();
    };
    match batch.engine.backend().split_whitespace().next() {
        Some("CUDA") => c"cuda".as_ptr(),
        Some("Metal") => c"metal".as_ptr(),
        Some("Vulkan") => c"vulkan".as_ptr(),
        _ => c"cpu".as_ptr(),
    }
}

#[repr(C)]
pub struct WordTiming {
    from: usize,
    to: usize,
    start: f64,
    end: f64,
}

#[repr(C)]
pub struct TextRow {
    bytes: *const u8,
    length: usize,
    start: f64,
    end: f64,
    words: *const WordTiming,
    count: usize,
}

/// # Safety
/// Live engine (exclusive), matching native model, n readable samples and one writable size_t.
/// Callbacks run synchronously on this thread. They must not re-enter the engine or
/// retain borrowed text or word slices past the return of the row callback.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_next(
    batch: *mut Batch,
    model: *const Models,
    pcm: *const f32,
    n: usize,
    delivery: u32,
    context: *mut c_void,
    control: Option<extern "C" fn(*mut c_void, usize) -> i32>,
    emit: Option<extern "C" fn(*mut c_void, *const TextRow) -> i32>,
    consumed: *mut usize,
) -> *const c_char {
    let Some(consumed) = (unsafe { consumed.as_mut() }) else {
        return c"Missing progress destination".as_ptr();
    };
    *consumed = 0;
    let (Some(batch), Some(model)) = (unsafe { (batch.as_mut(), model.as_ref()) }) else {
        return c"Missing model".as_ptr();
    };
    let Some(emit) = emit else {
        return c"Missing text receiver".as_ptr();
    };
    let Ok(lang) = model.one_lang(&batch.language) else {
        return put(&mut batch.buffer, "Unsupported language");
    };
    let samples = unsafe { samples(pcm, n) };
    let mode = match delivery {
        0 => Delivery::File,
        1 => Delivery::Stream,
        2 => Delivery::Language,
        _ => return put(&mut batch.buffer, "Invalid delivery mode"),
    };
    let result = batch.engine.next_with(
        samples,
        mode,
        usize::MAX,
        |x| Some(model.with_threads(|| model.asr.projection(x, lang))),
        |processed| control.is_some_and(|check| check(context, processed) != 0),
    );
    match result {
        Err(error) => {
            batch.engine.clear();
            put(&mut batch.buffer, &error)
        }
        Ok((n, segments)) => {
            // The recognizer already produced validated UTF-8 and
            // timings. Transfer one row at a time, without a JSON round trip.
            let mut words = Vec::new();
            for segment in segments {
                words.clear();
                words.extend(segment.words.iter().map(|w| WordTiming {
                    from: w.from,
                    to: w.to,
                    start: w.start,
                    end: w.end,
                }));
                let row = TextRow {
                    bytes: segment.text.as_ptr(),
                    length: segment.text.len(),
                    start: segment.start,
                    end: segment.end,
                    words: words.as_ptr(),
                    count: words.len(),
                };
                if emit(context, &row) != 0 {
                    // Do not let a failed receiver resume past a dropped row.
                    batch.engine.clear();
                    return c"Text receiver stopped".as_ptr();
                }
            }
            *consumed = n;
            ptr::null()
        }
    }
}

/// # Safety
/// Batch is null or exclusively borrowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_clear(batch: *mut Batch) {
    if let Some(b) = unsafe { batch.as_mut() } {
        b.engine.clear();
        b.buffer.clear();
    }
}

/// # Safety
/// Batch came from tinyasr_batch_new and will not be accessed again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_free(batch: *mut Batch) {
    if !batch.is_null() {
        drop(unsafe { Box::from_raw(batch) });
    }
}

/// Select the best language among the bundled languages for a bounded piece
/// of speech, sharing the frontend across language hypotheses.
///
/// # Safety
/// m is live and pcm has n readable samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_probe_language(
    m: *const Models,
    pcm: *const f32,
    n: usize,
) -> *const c_char {
    let Some(m) = (unsafe { m.as_ref() }) else {
        return ptr::null();
    };
    if !(2560..=256000).contains(&n) {
        return ptr::null();
    }
    let x = unsafe { samples(pcm, n) };
    if !x.iter().any(|s| s.abs() > 0.0001) {
        return ptr::null();
    }
    let languages = super::candidates(m, "");
    let Some((tokens, code)) = m.with_threads(|| {
        let (front, frames) = m.asr.prepare_full_audio(x)?;
        Some(m.asr.best_language(&front, frames, &languages, 1, false))
    }) else {
        return ptr::null();
    };
    let Some(code) = code.filter(|_| tokens.iter().filter(|t| t.id != 12).count() >= 3) else {
        return ptr::null();
    };
    super::lang_str(m, m.code(code))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_batch_is_an_error_and_consumes_no_samples() {
        let mut consumed = 87;
        // SAFETY: The entry point permits null arguments on error paths.
        let error = unsafe {
            tinyasr_batch_next(
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                0,
                0,
                ptr::null_mut(),
                None,
                None,
                &mut consumed,
            )
        };
        assert!(!error.is_null());
        assert_eq!(consumed, 0);
    }
}

#[cfg(test)]
mod english_checkpoint_integration {
    use super::*;
    use std::{ffi::CStr, path::PathBuf};
    fn fixture() -> Vec<f32> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../jfk.wav");
        let bytes = std::fs::read(path).unwrap();
        let data = bytes.windows(4).position(|w| w == b"data").unwrap() + 8;
        bytes[data..].chunks_exact(2)
            .map(|w| i16::from_le_bytes([w[0], w[1]]) as f32 / 32768.).collect()
    }
    fn contains_speech(text: &str) {
        let lower = text.to_ascii_lowercase();
        assert!(lower.contains("your country") && lower.contains("ask"), "unexpected text: {text}");
        assert!(text.chars().any(|c| matches!(c, '.' | ',' | '?' | '!')), "no punctuation: {text}");
        assert!(![".?", ".!", "?.", "!."].iter().any(|bad| text.contains(bad)),
            "duplicated sentence punctuation: {text}");
    }

    #[test]
    #[ignore = "requires pinned en.tzf and silero_vad.onnx in TINYASR_TEST_MODELS_DIR"]
    fn dedicated_english_file_and_live_abi() {
        let root = PathBuf::from(std::env::var_os("TINYASR_TEST_MODELS_DIR").unwrap());
        let raw = std::fs::read(root.join("en.tzf")).unwrap();
        let vad = std::fs::read(root.join("silero_vad.onnx")).unwrap();
        let pcm = fixture();
        let old = std::fs::read(root.join("en-ru-uk.tzf")).unwrap();
        let legacy = Models::load(crate::Files { asr: &old, vad: &vad }).unwrap();
        assert!(legacy.asr.pnc.is_none());
        assert_eq!(super::super::candidates(&legacy, "ru"), vec![1]);
        assert_eq!(super::super::candidates(&legacy, "uk"), vec![2]);
        drop(legacy);
        let mut error = [0i8; 1024];
        // SAFETY: all arrays and callback state outlive the native calls.
        unsafe {
            let model = crate::ffi::tinyasr_load(raw.as_ptr(), raw.len(), vad.as_ptr(), vad.len(),
                error.as_mut_ptr(), error.len());
            assert!(!model.is_null(), "{}", CStr::from_ptr(error.as_ptr()).to_string_lossy());
            assert_eq!(super::super::candidates(&*model, "en"), vec![0]);
            assert!((*model).asr.pnc.is_some());
            // A forced CAP boundary suppresses final punctuation; an
            // unfinished EOF preserves the original ellipsis contract.
            let words = || ["it", "was", "a", "wonderful", "night"].into_iter().enumerate()
                .map(|(i, text)| crate::Word { text: text.into(), start: i as f32 * 0.2,
                    end: i as f32 * 0.2 + 0.1, join: false }).collect::<Vec<_>>();
            let cues = |row: &[crate::Word]| row.iter().map(|w| (w.start, w.end)).collect::<Vec<_>>();
            let probe: Vec<_> = ["mr", "smith", "went", "home", "he", "slept"].into_iter()
                .map(|w| crate::text::W { w: w.into(), ..Default::default() }).collect();
            let ends = (*model).pnc_sentence_ends(0, &probe);
            assert_eq!(ends.len(), probe.len());
            assert!(!ends[0] && !ends[ends.len() - 1], "abbreviation or open last word became a cut");
            let mut forced = words();
            let original_cues = cues(&forced);
            (*model).restore_words(0, &mut forced, crate::PncBoundary::Open, 0., true);
            assert_eq!(cues(&forced), original_cues);
            assert!(!crate::text::is_end(&forced.last().unwrap().text, &(&*model).asr.langs[0]));
            let mut unfinished = words();
            (*model).restore_words(0, &mut unfinished, crate::PncBoundary::Unfinished, 0., true);
            assert_eq!(cues(&unfinished), original_cues);
            let final_word = &unfinished.last().unwrap().text;
            assert!(final_word.ends_with("...") || final_word.ends_with('…'), "unfinished: {final_word}");
            let lexical = |text: &str| text.split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty()).map(str::to_ascii_lowercase).collect::<Vec<_>>();
            let mut reference = Vec::new();
            for profile in [1, 0] {
                let batch = tinyasr_batch_new(raw.as_ptr(), raw.len(), c"en".as_ptr(), c"cpu".as_ptr(),
                    profile, error.as_mut_ptr(), error.len());
                assert!(!batch.is_null(), "{}", CStr::from_ptr(error.as_ptr()).to_string_lossy());
                assert!(tinyasr_batch_begin(batch, c"".as_ptr(), 0).is_null());
                extern "C" fn emit(context: *mut c_void, row: *const TextRow) -> i32 {
                    // SAFETY: native engine lends a valid row; state is exclusive.
                    let row = unsafe { &*row };
                    let out = unsafe { &mut *(context as *mut String) };
                    let bytes = unsafe { core::slice::from_raw_parts(row.bytes, row.length) };
                    let Ok(text) = core::str::from_utf8(bytes) else { return 1; };
                    if !(row.start >= 0. && row.end >= row.start) { return 1; }
                    if row.count > 0 {
                        let words = unsafe { core::slice::from_raw_parts(row.words, row.count) };
                        let mut previous = 0;
                        let mut end = row.start;
                        for word in words {
                            if !(previous <= word.from && word.from < word.to && word.to <= text.len()
                                && text.is_char_boundary(word.from) && text.is_char_boundary(word.to)
                                && word.start + 1e-4 >= end && word.end >= word.start && word.end <= row.end + 1e-4)
                            { return 1; }
                            previous = word.to;
                            end = word.end;
                        }
                    }
                    if !out.is_empty() { out.push(' '); }
                    out.push_str(text);
                    0
                }
                let mut out = String::new();
                let mut consumed = 0;
                let failure = tinyasr_batch_next(batch, model, pcm.as_ptr(), pcm.len(), 0,
                    (&mut out as *mut String).cast(), None, Some(emit), &mut consumed);
                assert!(failure.is_null(), "{}", if failure.is_null() { "".into() }
                    else { CStr::from_ptr(failure).to_string_lossy() });
                assert_eq!(consumed, pcm.len());
                contains_speech(&out);
                if reference.is_empty() { reference = lexical(&out); }
                else { assert_eq!(lexical(&out), reference); }
                eprintln!("profile={profile} {out}");
                tinyasr_batch_free(batch);
            }
            let file = crate::ffi::tinyasr_file_new(model, pcm.as_ptr(), pcm.len(), c"en".as_ptr(), 4);
            assert!(!file.is_null());
            let mut native = Vec::new();
            loop {
                let piece = crate::ffi::tinyasr_file_next(file);
                if piece.is_null() { break; }
                let row: serde_json::Value = serde_json::from_slice(CStr::from_ptr(piece).to_bytes()).unwrap();
                for word in row.as_array().unwrap() {
                    native.push(word["text"].as_str().unwrap().to_string());
                }
            }
            crate::ffi::tinyasr_file_free(file);
            let native = native.join(" ");
            contains_speech(&native);
            assert_eq!(lexical(&native), reference);
            eprintln!("native file {native}");
            let session = crate::ffi::tinyasr_session_new(model, c"en".as_ptr(), ptr::null(), None, 4, 0);
            assert!(!session.is_null());
            assert_eq!(CStr::from_ptr(crate::ffi::tinyasr_session_lang(session)).to_str().unwrap(), "en-US");
            let mut committed = Vec::new();
            let mut collect = |raw: *const c_char| {
                let mut count = 0;
                assert!(!raw.is_null());
                let json: serde_json::Value = serde_json::from_slice(CStr::from_ptr(raw).to_bytes()).unwrap();
                for event in json.as_array().unwrap() {
                    if event["type"] == "commit" {
                        for word in event["words"].as_array().unwrap() {
                            committed.push(word["text"].as_str().unwrap().to_string());
                            count += 1;
                        }
                    }
                }
                count
            };
            let mut early = 0;
            for part in pcm.chunks(4096) {
                early += collect(crate::ffi::tinyasr_session_push(session, part.as_ptr(), part.len()));
            }
            collect(crate::ffi::tinyasr_session_finish(session));
            assert!(early > 0, "live session did not commit any words before EOF");
            let out = committed.join(" ");
            contains_speech(&out);
            assert_eq!(lexical(&out), reference);
            eprintln!("live {out}");
            crate::ffi::tinyasr_session_free(session);
            crate::ffi::tinyasr_free(model);
        }
    }
}
