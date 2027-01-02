//! Read only catalogued TZF3–8 files. Verify the whole checkpoint for this
//! language before interpreting any lengths, metadata, shapes or vocabulary.
use half::f16;
use std::collections::{BTreeMap, BTreeSet};



struct Checkpoint {
    name: &'static str,
    codes: &'static [&'static str],
    size: usize,
    digest: [u8; 32],
}
include!(concat!(env!("OUT_DIR"), "/checkpoint.rs"));

fn checkpoint(language: &str) -> Result<(&'static Checkpoint, &'static str), &'static str> {
    let language = language.to_lowercase();
    MODELS
        .iter()
        .find_map(|m| {
            m.codes
                .iter()
                .find(|code| code.to_lowercase() == language)
                .map(|&code| (m, code))
        })
        .ok_or("Unknown TinyASR language")
}

pub fn model_name(language: &str) -> Result<&'static str, &'static str> {
    checkpoint(language).map(|(m, _)| m.name)
}

pub struct Language {
    pub code: &'static str,
    pub slot: usize,
    pub zap: bool,
    shared: usize,
    block: usize,
    first_all: bool,
    exclude: BTreeSet<char>,
}

impl Language {
    // Token blocks may be disjoint. Preserve original IDs for the embedding
    // lookup and EOU token, even when rows are removed for another script.
    pub fn ids(&self, pieces: &[String]) -> Vec<usize> {
        let start = self.shared + self.slot * self.block;
        let common = self.shared
            + if self.first_all && self.slot != 0 {
                self.block
            } else {
                0
            };
        (0..common)
            .chain(start..start + self.block)
            .filter(|&i| !pieces[i].chars().any(|c| self.exclude.contains(&c)))
            .collect()
    }
}

pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

// Verify at the parser boundary even for direct WASM callers. Web Crypto
// runs the same SHA-256 check outside the inference worker's CPU loop.
#[cfg(target_arch = "wasm32")]
async fn matches_digest(bytes: &[u8], expected: &[u8; 32]) -> bool {
    use wasm_bindgen::prelude::*;
    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(catch, js_namespace = ["globalThis", "crypto", "subtle"])]
        fn digest(algorithm: &str, data: &[u8]) -> Result<js_sys::Promise, JsValue>;
    }
    let Ok(promise) = digest("SHA-256", bytes) else {
        return false;
    };
    let Ok(result) = wasm_bindgen_futures::JsFuture::from(promise).await else {
        return false;
    };
    js_sys::Uint8Array::new(&result).to_vec() == expected
}

#[cfg(not(target_arch = "wasm32"))]
async fn matches_digest(bytes: &[u8], expected: &[u8; 32]) -> bool {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).as_slice() == expected
}

impl<'a> Reader<'a> {
    pub async fn new(bytes: &'a [u8], language: &str) -> Result<(Self, Language), &'static str> {
        let (model, code) = checkpoint(language)?;
        if bytes.len() != model.size || !matches_digest(bytes, &model.digest).await {
            return Err(
                "TinyASR model does not match selected language (size or SHA-256 mismatch)",
            );
        }
        let mut r = Self { bytes, pos: 4 };
        let cfg: BTreeMap<_, _> = (0..r.count()).map(|_| (r.string(), r.count())).collect();
        let meta: BTreeMap<_, _> = (0..r.count()).map(|_| (r.string(), r.string())).collect();
        let n = cfg["n_langs"];
        // Keep the public English code stable. TZF8 names the default
        // English locale explicitly, while older models use `en`.
        let checkpoint_code = if model.name == "en.tzf" && code == "en" {
            "en-US"
        } else {
            code
        };
        let slot = (0..n)
            .find(|i| meta[format!("lang.{i}").as_str()] == checkpoint_code)
            .ok_or("Language missing from checkpoint")?;
        let own = |i: usize| {
            meta.get(format!("lang.{i}.own").as_str())
                .copied()
                .unwrap_or("")
        };
        let mine: BTreeSet<_> = own(slot).chars().collect();
        let exclude = (0..n)
            .flat_map(|i| own(i).chars())
            .filter(|c| !mine.contains(c))
            .collect();
        let selected = Language {
            code,
            slot,
            zap: cfg.get("arch") == Some(&1),
            shared: cfg["shared"],
            block: cfg["lang_size"],
            first_all: cfg.get("first_block_all") != Some(&0),
            exclude,
        };
        Ok((r, selected))
    }

    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let start = self.pos;
        self.pos += N;
        self.bytes[start..self.pos].try_into().unwrap()
    }

    pub fn count(&mut self) -> usize {
        u32::from_le_bytes(self.bytes()) as usize
    }

    pub fn string(&mut self) -> &'a str {
        let len = u16::from_le_bytes(self.bytes()) as usize;
        self.pos += len;
        std::str::from_utf8(&self.bytes[self.pos - len..self.pos]).unwrap()
    }

    // Keep the immutable checkpoint as the source for every view. Unneeded
    // tensors can be skipped without allocating or converting their payloads.
    pub fn tensor(&mut self) -> Tensor<'a> {
        let quantized = self.bytes::<1>()[0] != 0;
        let shape: Vec<_> = (0..self.bytes::<1>()[0]).map(|_| self.count()).collect();
        let n: usize = shape.iter().product();
        let payload = if quantized {
            let bits = self.bytes::<1>()[0] as usize;
            let group = self.count();
            let half = self.bytes::<1>()[0] != 0;
            let rows = shape[0];
            let groups = (n / rows).div_ceil(group);
            let codes = self.aligned(rows * groups * group * bits / 8);
            let scales = self.aligned(rows * groups * if half { 2 } else { 4 });
            Payload::Quantized {
                bits,
                group,
                half,
                codes,
                scales,
            }
        } else {
            Payload::Float(self.aligned(n * 4))
        };
        Tensor { shape, payload }
    }

    // TZF8 embeds a self-contained punctuation model after the vocabulary.
    // The pinned checkpoint has already passed the complete-file SHA-256.
    pub(crate) fn punctuation(&mut self) -> Result<Option<tinyasr::tpnc::Tpnc>, &'static str> {
        if &self.bytes[..4] != b"TZF8" {
            return Ok(None);
        }
        let len = self.count();
        let raw = self
            .bytes
            .get(self.pos..)
            .ok_or("Missing TZF8 punctuation section")?;
        if raw.len() != len {
            return Err("Invalid TZF8 punctuation section length");
        }
        if len == 0 {
            return Ok(None);
        }
        tinyasr::tpnc::Tpnc::from_bytes(raw).map(Some)
    }

    fn aligned(&mut self, len: usize) -> &'a [u8] {
        let start = self.pos.next_multiple_of(4);
        self.pos = start + len;
        &self.bytes[start..self.pos]
    }
}

pub struct Tensor<'a> {
    pub shape: Vec<usize>,
    payload: Payload<'a>,
}

enum Payload<'a> {
    Float(&'a [u8]),
    Quantized {
        bits: usize,
        group: usize,
        half: bool,
        codes: &'a [u8],
        scales: &'a [u8],
    },
}

impl Tensor<'_> {
    // A binary16 scale and a signed nibble have only 2^20 possible
    // products. Tabulate their *exact* old f32 -> f16 rounding once. Write
    // straight into [input,output], avoiding two full float matrices.
    pub fn pack_linear(&self, bank: &mut Vec<u16>) -> bool {
        let Payload::Quantized {
            bits: 4,
            group: 64,
            half: true,
            codes,
            scales,
        } = self.payload
        else {
            return false;
        };
        let &[rows, cols] = self.shape.as_slice() else {
            return false;
        };
        static PRODUCTS: std::sync::LazyLock<Vec<[u16; 16]>> = std::sync::LazyLock::new(|| {
            (0..=u16::MAX)
                .map(|bits| {
                    let scale = f16::from_bits(bits).to_f32();
                    std::array::from_fn(|q| f16::from_f32((q as f32 - 8.) * scale).to_bits())
                })
                .collect()
        });

        let products = PRODUCTS.as_slice();
        let start = bank.len();
        bank.resize(start + rows * cols, 0);
        let dst = &mut bank[start..];
        let groups = cols.div_ceil(64);
        for group in 0..groups {
            let count = (cols - group * 64).min(64);
            let out = &mut dst[group * 64 * rows..];
            for row in 0..rows {
                let i = row * groups + group;
                let scale = u16::from_le_bytes([scales[i * 2], scales[i * 2 + 1]]);
                let lut = &products[scale as usize];
                let bytes = &codes[i * 32..][..32];
                for (j, &q) in bytes[..count / 2].iter().enumerate() {
                    out[(2 * j) * rows + row] = lut[(q & 15) as usize];
                    out[(2 * j + 1) * rows + row] = lut[(q >> 4) as usize];
                }
                if !count.is_multiple_of(2) {
                    out[(count - 1) * rows + row] = lut[(bytes[count / 2] & 15) as usize];
                }
            }
        }
        true
    }

    pub fn unpack(self) -> (Vec<usize>, Vec<f32>) {
        let shape = self.shape;
        let (bits, group, half, codes, scales) = match self.payload {
            Payload::Float(bytes) => {
                let values = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                return (shape, values);
            }
            Payload::Quantized {
                bits,
                group,
                half,
                codes,
                scales,
            } => (bits, group, half, codes, scales),
        };
        let n: usize = shape.iter().product();
        let cols = n / shape[0];
        let stride = cols.next_multiple_of(group);
        let mut values = Vec::with_capacity(n);
        for row in 0..shape[0] {
            for col in (0..cols).step_by(group) {
                let base = row * stride + col;
                let i = base / group;
                let scale = if half {
                    f16::from_le_bytes([scales[2 * i], scales[2 * i + 1]]).to_f32()
                } else {
                    f32::from_le_bytes(scales[4 * i..4 * i + 4].try_into().unwrap())
                };
                let len = group.min(cols - col);
                if bits == 4 {
                    for &q in &codes[base / 2..(base + len) / 2] {
                        values.push(((q & 15) as f32 - 8.0) * scale);
                        values.push(((q >> 4) as f32 - 8.0) * scale);
                    }
                    if !len.is_multiple_of(2) {
                        values.push(((codes[(base + len) / 2] & 15) as f32 - 8.0) * scale);
                    }
                } else {
                    values.extend(
                        codes[base..base + len]
                            .iter()
                            .map(|&x| x as i8 as f32 * scale),
                    );
                }
            }
        }
        (shape, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_header_is_rejected_before_parsing() {
        assert!(pollster::block_on(Reader::new(b"TZF3", "ru")).is_err());
    }

    #[test]
    fn direct_packing_preserves_every_rounded_value_and_ignores_padding() {
        for cols in [1usize, 16, 63, 64, 65, 130, 512] {
            let rows = 7usize;
            let groups = cols.div_ceil(64) * rows;
            let codes = (0..groups * 32)
                .map(|i| (i * 53 + 7) as u8)
                .collect::<Vec<_>>();
            let scales = (0..groups)
                .flat_map(|i| f16::from_f32((i as f32 + 0.0625) / 997.).to_le_bytes())
                .collect::<Vec<_>>();
            let tensor = Tensor {
                shape: vec![rows, cols],
                payload: Payload::Quantized {
                    bits: 4,
                    group: 64,
                    half: true,
                    codes: &codes,
                    scales: &scales,
                },
            };
            let mut packed = vec![0xbeef; 4];
            assert!(tensor.pack_linear(&mut packed));
            let (_, values) = tensor.unpack();
            assert_eq!(&packed[..4], &[0xbeef; 4]);
            assert_eq!(packed.len(), 4 + rows * cols);
            for c in 0..cols {
                for r in 0..rows {
                    assert_eq!(
                        packed[4 + c * rows + r],
                        f16::from_f32(values[r * cols + c]).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn int4_reads_low_nibble_first_and_skips_row_padding() {
        let mut bytes = vec![1, 2];
        for n in [2u32, 3] {
            bytes.extend(n.to_le_bytes());
        }
        bytes.push(4);
        bytes.extend(4u32.to_le_bytes());
        bytes.push(1);
        bytes.extend([0x98, 0xfa, 0x70, 0xff]);
        for scale in [0.5, 2.0] {
            bytes.extend(f16::from_f32(scale).to_le_bytes());
        }
        let mut r = Reader {
            bytes: &bytes,
            pos: 0,
        };
        assert_eq!(
            r.tensor().unpack(),
            (vec![2, 3], vec![0., 0.5, 1., -16., -2., 14.])
        );
    }
}

#[cfg(test)]
mod language_tests {
    use super::*;

    #[test]
    fn disjoint_tokens_and_scripts() {
        let mut lang = Language {
            code: "ru",
            slot: 2,
            zap: false,
            shared: 2,
            block: 2,
            first_all: true,
            exclude: ['ґ'].into(),
        };
        let words = ["blank", "shared", "en", "en", "a", "b", "ґ", "c"].map(String::from);
        assert_eq!(lang.ids(&words), [0, 1, 2, 3, 7]);
        lang.first_all = false;
        assert_eq!(lang.ids(&words), [0, 1, 7]);
        lang.slot = 0;
        assert_eq!(lang.ids(&words), [0, 1, 2, 3]);
        lang.block = 0;
        lang.shared = 8;
        assert_eq!(lang.ids(&words), [0, 1, 2, 3, 4, 5, 7]);
    }

    #[test]
    fn catalogue_maps_codes_to_one_package() {
        assert_eq!(MODELS.len(), 38);
        assert_eq!(model_name("EN").unwrap(), "en.tzf");
        assert_eq!(model_name("ru").unwrap(), "en-ru-uk.tzf");
        assert_eq!(MODELS.iter().map(|m| m.codes.len()).sum::<usize>(), 94);
        assert_eq!(model_name("ru"), model_name("UK"));
        assert_eq!(model_name("zh-Hant").unwrap(), "zh.tzf");
        assert_eq!(model_name("no-Bokmål").unwrap(), "nl-sv-no-da-is-af.tzf");
        assert!(model_name("xx").is_err());
    }
}
