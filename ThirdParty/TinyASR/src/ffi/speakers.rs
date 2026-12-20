//! The speaker device is reusable. The meeting state and reference voices
//! are cleared for each request before the first frame is processed.
use super::{bytes, put, samples};
use core::{ffi::c_char, ptr};
use tinyasr_gpu::speaker::groups::{Live, Meeting, Turn};

pub struct Speakers {
    meeting: Meeting,
    live: Live,
    out: Vec<u8>,
}

/// # Safety
/// Both checkpoints must be verified, readable buffers of the declared sizes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speakers_new(
    seg: *const u8,
    seg_len: usize,
    voice: *const u8,
    voice_len: usize,
) -> *mut Speakers {
    let (Some(seg), Some(voice)) = (unsafe { (bytes(seg, seg_len), bytes(voice, voice_len)) })
    else {
        return ptr::null_mut();
    };
    match Meeting::new(seg, voice, "auto") {
        Ok(meeting) => Box::into_raw(Box::new(Speakers {
            meeting,
            live: Live::default(),
            out: vec![],
        })),
        Err(_) => ptr::null_mut(),
    }
}

/// # Safety
/// The caller has exclusive use of the engine for this recording.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speakers_begin(s: *mut Speakers, count: usize) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else {
        return 0;
    };
    s.out.clear();
    i32::from(s.meeting.begin(count).is_ok())
}

/// # Safety
/// s is exclusively borrowed. The PCM buffer has n readable samples.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speakers_enroll(
    s: *mut Speakers,
    pcm: *const f32,
    n: usize,
) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else {
        return 0;
    };
    i32::from(s.meeting.enroll(unsafe { samples(pcm, n) }).is_ok())
}

/// # Safety
/// Pass the same audio throughout an exclusive recording, n readable samples per call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speakers_step(s: *mut Speakers, pcm: *const f32, n: usize) -> i32 {
    let Some(s) = (unsafe { s.as_mut() }) else {
        return -1;
    };
    match s.meeting.step(unsafe { samples(pcm, n) }) {
        Ok(done) => i32::from(done),
        Err(_) => -1,
    }
}

/// # Safety
/// s is exclusively borrowed. Returned data remains valid until the next call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speakers_finish(s: *mut Speakers) -> *const c_char {
    let Some(s) = (unsafe { s.as_mut() }) else {
        return ptr::null();
    };
    let Ok(turns) = s.meeting.finish() else {
        return ptr::null();
    };
    output(s, turns)
}

/// # Safety
/// The engine belongs to this live session only. Each packet has n samples.
/// A null return is a failure. An empty string means no new observations yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speakers_live(
    s: *mut Speakers,
    pcm: *const f32,
    n: usize,
    finish: i32,
) -> *const c_char {
    let Some(s) = (unsafe { s.as_mut() }) else {
        return ptr::null();
    };
    if (pcm.is_null() && n > 0) || n > 4096 {
        return ptr::null();
    }
    match s
        .live
        .push(&mut s.meeting, unsafe { samples(pcm, n) }, finish != 0)
    {
        Ok(Some(turns)) => output(s, turns),
        Ok(None) => c"".as_ptr(),
        Err(_) => ptr::null(),
    }
}

fn output(s: &mut Speakers, turns: Vec<Turn>) -> *const c_char {
    let rows: Vec<_> = turns
        .into_iter()
        .map(|v| {
            serde_json::json!({
                "start":v.start,"end":v.end,"speaker":v.speaker,"reference":v.reference
            })
        })
        .collect();
    put(&mut s.out, &serde_json::Value::Array(rows).to_string())
}

/// # Safety
/// s is null or an engine created by this module with no outstanding borrows.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speakers_free(s: *mut Speakers) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}
