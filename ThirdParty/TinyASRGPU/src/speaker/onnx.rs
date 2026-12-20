//! Only the raw float initializers of the two pinned models are needed.
//! No ONNX code, operator, file reference or shape is executed from the wire.
//! Tensor order is fixed by the SHA-256 checks in the browser loader.

const INVALID: &str = "Invalid speaker checkpoint";

fn varint(buf: &mut &[u8]) -> Result<usize, &'static str> {
    let mut n = 0;
    for shift in (0..usize::BITS).step_by(7) {
        let (&b, tail) = buf.split_first().ok_or(INVALID)?;
        *buf = tail;
        n |= usize::from(b & 127) << shift;
        if b < 128 {
            return Ok(n);
        }
    }
    Err(INVALID)
}

fn fields(mut buf: &[u8], field: usize, max: usize) -> Result<Vec<&[u8]>, &'static str> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let tag = varint(&mut buf)?;
        let len = match tag & 7 {
            0 => {
                varint(&mut buf)?;
                continue;
            }
            1 => 8,
            2 => varint(&mut buf)?,
            5 => 4,
            _ => return Err(INVALID),
        };
        let (value, tail) = buf.split_at_checked(len).ok_or(INVALID)?;
        buf = tail;
        if tag == (field << 3) | 2 {
            if out.len() == max {
                return Err(INVALID);
            }
            out.push(value);
        }
    }
    Ok(out)
}

pub(super) struct Tensors<'a>(Vec<&'a [u8]>);

impl<'a> Tensors<'a> {
    pub fn new(model: &'a [u8], count: usize) -> Result<Self, &'static str> {
        let graph = fields(model, 7, 1)?.pop().ok_or(INVALID)?;
        let mut raw = Vec::new();
        for tensor in fields(graph, 5, count)? {
            raw.push(fields(tensor, 9, 1)?.pop().ok_or(INVALID)?);
        }
        if raw.len() != count {
            return Err(INVALID);
        }
        Ok(Self(raw))
    }

    pub fn read(&self, index: usize, len: usize) -> Result<Vec<f32>, &'static str> {
        let b = self.0.get(index).ok_or(INVALID)?;
        if b.len() != len * 4 {
            return Err(INVALID);
        }
        let data: Vec<_> = b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect();
        if data.iter().any(|x| !x.is_finite()) {
            return Err(INVALID);
        }
        Ok(data)
    }
}

#[test]
fn rejects_truncated_and_oversized_fields() {
    for data in [
        vec![],
        vec![58, 1],
        vec![255; 12],
        vec![58, 9, 42, 6, 74, 4, 0, 0, 0, 0],
        vec![58, 3, 42, 1, 0],
    ] {
        assert!(Tensors::new(&data, 1).is_err());
    }
    let data = [58, 8, 42, 6, 74, 4, 0, 0, 128, 63];
    let t = Tensors::new(&data, 1).unwrap();
    assert_eq!(t.read(0, 1).unwrap(), [1.]);
    assert!(t.read(0, 2).is_err());
    assert!(Tensors::new(&data, 2).is_err());
}
