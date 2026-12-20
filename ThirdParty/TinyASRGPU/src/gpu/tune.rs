//! Compare two recurrent layouts on four equal speaker layers.
use super::{Usage, make_buffer, w};

const GROUPS: usize = 4;
const COUNT: u32 = GROUPS as u32 * 2;
pub(super) const BYTES: u64 = COUNT as u64 * 8;

pub(super) struct Trial {
    pub queries: w::QuerySet,
    resolved: w::Buffer,
}

impl Trial {
    pub fn new(device: &w::Device) -> Self {
        let queries = device.create_query_set(&w::QuerySetDescriptor {
            label: Some("Kernel comparison"),
            ty: w::QueryType::Timestamp,
            count: COUNT,
        });
        let resolved = make_buffer(
            device,
            "Kernel timings",
            BYTES,
            Usage::QUERY_RESOLVE | Usage::COPY_SRC,
        );
        Self { queries, resolved }
    }

    pub fn resolve(&self, commands: &mut w::CommandEncoder, dst: &w::Buffer, offset: u64) {
        commands.resolve_query_set(&self.queries, 0..COUNT, &self.resolved, 0);
        commands.copy_buffer_to_buffer(&self.resolved, 0, dst, offset, BYTES);
    }
}

pub(super) fn prefer_alternative(raw: &[u32]) -> bool {
    let mut span = [0u64; GROUPS];
    for (time, words) in span.iter_mut().zip(raw.as_chunks::<4>().0) {
        let ticks = |lo: u32, hi: u32| (hi as u64) << 32 | lo as u64;
        *time = ticks(words[2], words[3]).saturating_sub(ticks(words[0], words[1]));
    }
    // A, B, B, A. Ignore a missing/non-monotonic
    // timestamp and require a measurable win over the default path.
    let baseline = span[0].min(span[3]);
    let candidate = span[1].min(span[2]);
    candidate > 0 && (candidate as f64) < 0.97 * baseline as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timestamps_require_valid_pairs_and_a_clear_improvement() {
        fn votes(durations: [u64; GROUPS]) -> bool {
            let mut raw = [0u32; GROUPS * 4];
            for (i, d) in durations.iter().enumerate() {
                let start = (1u64 << 32) - 20;
                let end = start + d;
                raw[i * 4..i * 4 + 4].copy_from_slice(&[
                    start as u32,
                    (start >> 32) as u32,
                    end as u32,
                    (end >> 32) as u32,
                ]);
            }
            prefer_alternative(&raw)
        }
        assert!(votes([110, 90, 92, 100]));
        assert!(!votes([80, 95, 90, 85]));
        assert!(!votes([101, 98, 99, 100]));
        assert!(!votes([0, 10, 5, 100]));
        assert!(!votes([100, 0, 20, 100]));
        assert!(!prefer_alternative(&[]));
    }
}
