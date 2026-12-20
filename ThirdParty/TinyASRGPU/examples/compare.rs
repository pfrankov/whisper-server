//! Run identical file recognition on one or two explicit devices, without Swift or an HTTP client.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{self, Read},
    time::Instant,
};
use tinyasr_gpu::server::Engine;

const WAV_LIMIT: usize = 44 + 7200 * 32000;

fn read(path: &str, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take((limit + 1) as u64).read_to_end(&mut bytes))
        .map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() > limit {
        return Err(format!("Input exceeds {limit} bytes: {path}"));
    }
    Ok(bytes)
}

fn audio(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() < 44 + 5120
        || data.len() > WAV_LIMIT
        || !data.len().is_multiple_of(2)
        || &data[..4] != b"RIFF"
        || data[4..8] != ((data.len() - 8) as u32).to_le_bytes()
        || &data[8..20] != b"WAVEfmt \x10\0\0\0"
        || &data[20..36] != b"\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0"
        || &data[36..40] != b"data"
        || data[40..44] != ((data.len() - 44) as u32).to_le_bytes()
    {
        return Err("Expected a canonical mono 16 kHz PCM16 WAV with a 44-byte header".into());
    }
    Ok(data[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.)
        .collect())
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn run() -> Result<(), String> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if !(5..=6).contains(&args.len()) {
        return Err(
            "Usage: compare cuda,vulkan MODEL.tzf RECORDING.wav LANGUAGE RUNS [VOCABULARY.txt]"
                .into(),
        );
    }
    let backends: Vec<_> = args[0].split(',').collect();
    if backends.len() > 2
        || (backends.len() == 2 && backends[0] == backends[1])
        || backends
            .iter()
            .any(|b| !matches!(*b, "metal" | "vulkan" | "cuda" | "cpu"))
    {
        return Err("Choose one or two explicit backends".into());
    }
    let runs = args[4]
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=20).contains(n))
        .ok_or("Expected 1 to 20 runs")?;
    let limit = match env::var("TINYASR_COMPARE_WINDOWS") {
        Ok(raw) => raw
            .parse::<usize>()
            .ok()
            .filter(|n| *n > 0 && *n <= 144)
            .ok_or("Invalid window limit")?,
        Err(_) => usize::MAX,
    };
    let terms = args
        .get(5)
        .map(|path| read(path, 65536).and_then(|x| String::from_utf8(x).map_err(|e| e.to_string())))
        .transpose()?
        .unwrap_or_default();
    let bytes = read(&args[2], WAV_LIMIT)?;
    let pcm = audio(&bytes)?;
    let model = read(&args[1], 128 << 20)?;
    println!(
        "{}",
        json!({"kind":"input","os":env::consts::OS,"wav_sha256":sha(&bytes),
        "weights_sha256":sha(&model),"language":args[3],"samples":pcm.len(),"beam":4,
        "runs":runs,"external_terms":terms.lines().count(),"window_limit":(limit!=usize::MAX).then_some(limit)})
    );
    drop(bytes);
    let mut engines = vec![];
    for &backend in &backends {
        let timer = Instant::now();
        let engine = Engine::new(&model, &args[3], backend)?;
        if !engine.backend().to_lowercase().starts_with(backend) {
            return Err(format!("Requested {backend}, got {}", engine.backend()));
        }
        println!(
            "{}",
            json!({"kind":"setup","backend":backend,"device":engine.backend(),"seconds":timer.elapsed().as_secs_f64()})
        );
        engines.push(engine);
    }
    let mut prior = vec![None; engines.len()];
    for pass in 0..=runs {
        for i in 0..engines.len() {
            // Reverse each even round to balance order, including the first vs. last device.
            let index = if pass > 0 && pass % 2 == 0 {
                engines.len() - i - 1
            } else {
                i
            };
            let backend = backends[index];
            let engine = &mut engines[index];
            let started = Instant::now();
            engine.begin(&terms, 4)?;
            let mut offset = 0;
            let mut segments = Vec::new();
            while offset < pcm.len() {
                let (n, block) = engine.next(&pcm[offset..], limit)?;
                if n == 0 || n > pcm.len() - offset {
                    return Err("Invalid window length".into());
                }
                segments.push((offset, block));
                offset += n;
            }
            let elapsed = started.elapsed().as_secs_f64();
            engine.clear();
            if !engine.backend().to_lowercase().starts_with(backend) {
                return Err("Backend changed during the run".into());
            }
            let mut parts = Vec::new();
            let calls = segments.len();
            let mut word_times = Vec::new();
            let mut timeline = Vec::new();
            for (base, batch) in segments {
                let at = base as f64 / 16000.;
                for segment in batch {
                    if !segment.text.is_empty() {
                        let sample = |x: f64| ((at + x) * 16000.).round() as u64;
                        timeline.push((
                            sample(segment.start),
                            sample(segment.end),
                            segment.words.len(),
                            segment.text.len(),
                        ));
                        parts.push(segment.text)
                    }
                    for word in segment.words {
                        if !(0. <= word.start
                            && word.start <= word.end
                            && word.end + at <= pcm.len() as f64 / 16000. + 0.0001)
                        {
                            return Err("Invalid time in result".into());
                        }
                        word_times.push(((at + word.start) * 16000.).round() as u64);
                        word_times.push(((at + word.end) * 16000.).round() as u64);
                    }
                }
            }
            let text = parts.join(" ");
            let digest = sha(text.as_bytes());
            let times =
                sha(&serde_json::to_vec(&(timeline, &word_times)).map_err(|e| e.to_string())?);
            if let Some((ref t, ref a)) = prior[index] {
                if t != &digest || a != &times {
                    return Err(format!("Non-deterministic {backend} result at pass {pass}"));
                }
            } else {
                prior[index] = Some((digest.clone(), times.clone()));
                println!(
                    "{}",
                    json!({"kind":"transcript","backend":backend,"text":text})
                );
            }
            println!(
                "{}",
                json!({"kind":if pass==0{"warmup"}else{"measurement"},"backend":backend,
                "device":engine.backend(),"pass":pass,"seconds":elapsed,"realtime":pcm.len() as f64/16000./elapsed,
                "batches":calls,"segments":parts.len(),"words":word_times.len()/2,"text_sha256":digest,"timing_sha256":times})
            );
        }
    }
    Ok(())
}
fn main() -> io::Result<()> {
    run().map_err(io::Error::other)
}
