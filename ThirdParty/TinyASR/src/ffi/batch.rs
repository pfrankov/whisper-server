//! ABI for the native TinyASR GPU port. PCM, dictionaries and checkpoints
//! are borrowed for the duration of a single call, never retained from Swift.
use super::{Models, bytes, put, samples, text};
use core::{ffi::c_char, ptr};
use flate2::read::GzDecoder;
use std::io::Read;
use tinyasr_gpu::server::Engine;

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
    error: *mut c_char,
    capacity: usize,
) -> *mut Batch {
    let (source, language, backend) =
        unsafe { (bytes(asr, asr_len), text(language), text(backend)) };
    match Engine::new(source.unwrap_or_default(), language, backend) {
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
    beam: u32,
) -> *const c_char {
    let Some(batch) = (unsafe { batch.as_mut() }) else {
        return c"Missing model".as_ptr();
    };
    batch.engine.clear();
    match batch.engine.begin(unsafe { text(terms) }, beam) {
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

/// # Safety
/// Live engine (exclusive), matching native model, n readable samples, and one writable size_t.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_batch_next(
    batch: *mut Batch,
    model: *const Models,
    pcm: *const f32,
    n: usize,
    limit: usize,
    consumed: *mut usize,
) -> *const c_char {
    let (Some(batch), Some(model), Some(consumed)) =
        (unsafe { (batch.as_mut(), model.as_ref(), consumed.as_mut()) })
    else {
        return ptr::null();
    };
    *consumed = 0;
    let Some(lang) = model.asr.lang_index(&batch.language) else {
        return put(&mut batch.buffer, "Unsupported language");
    };
    let samples = unsafe { samples(pcm, n) };
    let result = batch.engine.next_with(samples, limit, |x| {
        Some(model.with_threads(|| model.asr.projection(x, lang)))
    });
    match result {
        Err(error) => put(&mut batch.buffer, &error),
        Ok((n, segments)) => {
            *consumed = n;
            let mut rows = Vec::with_capacity(segments.len());
            for s in segments {
                let words: Vec<_> = s
                    .words
                    .iter()
                    .map(|w| serde_json::json!([w.from, w.to, w.start, w.end]))
                    .collect();
                rows.push(
                    serde_json::json!({"text":s.text,"start":s.start,"end":s.end,"words":words}),
                );
            }
            put(
                &mut batch.buffer,
                &serde_json::Value::Array(rows).to_string(),
            )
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
    let languages = crate::allowed(m, &[]);
    let (tokens, code) = m.with_threads(|| m.full(x, &languages, 1, false));
    let Some(code) = code.filter(|_| tokens.iter().filter(|t| t.id != 12).count() >= 3) else {
        return ptr::null();
    };
    super::lang_str(m, m.code(code))
}
