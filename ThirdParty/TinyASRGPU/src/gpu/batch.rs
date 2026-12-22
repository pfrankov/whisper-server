//! Pack independent, different-length sequences into one submission. The
//! convolutional front end has the largest activations but only 10–11 steps.
//! Run it once per input in shared scratch. Keep each embedding alive until
//! the much longer stack consumes it. Store matching tensors back to back
//! so a single matrix multiply can use rows from several sequences.
use super::{Dispatch, Plan};
use crate::graph::{Front, Op};

pub(super) const LANES: usize = 12;
pub(super) const ALIGNMENT: usize = 256;
pub(super) const PARAM_BYTES: usize = 64;
pub(super) const BINDING_BYTES: usize = PARAM_BYTES * LANES;
const _: () = assert!(BINDING_BYTES.is_multiple_of(ALIGNMENT));

pub(super) struct Kernel {
    pub name: &'static str,
    pub groups: [u32; 3],
}

pub(super) struct Batch {
    pub program: Vec<Kernel>,
    pub uniforms: Vec<u8>,
    pub stride: usize,
    pub size: usize,
    pub outputs: Vec<(usize, usize)>,
}

struct Lane<'a> {
    plan: &'a Plan,
    input: usize,
    link: usize,
    front: Vec<usize>,
    body: Vec<usize>,
}

fn reserve(end: &mut usize, len: usize) -> usize {
    let offset = *end;
    *end += len;
    offset
}

fn place(slots: &mut [usize], end: &mut usize) {
    for n in slots {
        *n = reserve(end, *n);
    }
}

impl<'a> Lane<'a> {
    fn new(plan: &'a Plan, end: &mut usize, live: Option<&Front<'_>>) -> Self {
        let input = reserve(end, plan.steps[0].x.len());
        let mut front = vec![0; plan.sizes.len()];
        let mut body = front.clone();
        // The first convolution reads input directly. No im2col storage.
        for (i, s) in plan.steps.iter().enumerate().skip(1) {
            if i + 1 < plan.front_end {
                let out = live.map_or(s.out, |f| f.steps[i].out);
                front[out.id] = front[out.id].max(out.len());
            } else {
                body[s.out.id] = body[s.out.id].max(s.out.len());
            }
        }
        Self {
            plan,
            input,
            link: plan.steps[plan.front_end - 1].out.id,
            front,
            body,
        }
    }
}

fn across_windows(op: Op) -> bool {
    matches!(
        op,
        Op::Linear { .. }
            | Op::Gate { .. }
            | Op::Norm { .. }
            | Op::Resize
            | Op::Scaled { .. }
            | Op::Energy
            | Op::Rms {
                trim_padding: false,
                ..
            }
            | Op::Bypass { factor: 1, .. }
            | Op::Concat
    )
}

impl Batch {
    // The first patch and projection are fused. Repeat the resulting
    // front end per sequence, then dispatch the shared stack once.
    pub fn slots(template: &Plan, count: usize) -> usize {
        (template.front_end - 1) * count + (template.steps.len() - template.front_end)
    }

    // Bound the queue by the longest plan admitted to this group.
    pub fn capacity(template: &Plan, bytes: u64) -> usize {
        let mut input = 0;
        let lane = Lane::new(template, &mut input, None);
        let link = lane.body[lane.link];
        let front: usize = lane.front.iter().sum();
        let body: usize = lane.body.iter().sum();
        let limit = (bytes / 4) as usize;
        (1..=LANES)
            .rev()
            .find(|&n| (input + link) * n + front.max((body - link) * n) <= limit)
            .unwrap_or(1)
    }

    pub fn new(plans: &[Plan]) -> Self {
        Self::pack(plans, None)
    }

    pub fn live(plan: &Plan, keep: usize) -> (Self, usize) {
        let front = plan.front(keep);
        let batch = Self::pack(std::slice::from_ref(plan), Some(&front));
        (batch, front.offset)
    }

    fn pack(plans: &[Plan], live: Option<&Front<'_>>) -> Self {
        let count = plans.len();
        let template = &plans[0];
        let split = template.front_end;
        let n = Self::slots(template, count);
        // A single lane uses only the first 64 bytes of each dynamic
        // binding. Align successive records to the 256-byte WebGPU limit.
        // The backing buffer still reserves a full array at every offset.
        let stride = (PARAM_BYTES * count).next_multiple_of(ALIGNMENT);
        let mut batch = Self {
            stride,
            program: Vec::with_capacity(n),
            uniforms: vec![0; n * stride],
            size: 0,
            outputs: Vec::with_capacity(count),
        };
        let mut end = 0;
        let mut lanes: Vec<_> = plans.iter().map(|p| Lane::new(p, &mut end, live)).collect();
        // Each slot has a fixed base and enough space for its largest use.
        // Give the front-end outputs their own space beside the shared
        // scratch, as they must all survive until the stack starts.
        let link = lanes[0].link;
        let mut bases = vec![0; template.sizes.len()];
        for lane in &lanes {
            for (size, &n) in bases.iter_mut().zip(&lane.body) {
                *size += n;
            }
        }
        let link_start = if live.is_some() {
            // Live input always has one lane. Leave its embedding at one
            // fixed address after the largest possible feature upload.
            // Later uses of this slot get independent scratch space.
            debug_assert_eq!(count, 1);
            end = crate::weights::MAX_TIME * 2 * crate::fbank::BINS;
            reserve(&mut end, template.steps[split - 1].out.len())
        } else {
            reserve(&mut end, std::mem::take(&mut bases[link]))
        };
        let shared = end;
        place(&mut bases, &mut end);
        let replacement = bases[link];
        bases[link] = link_start;
        let mut next = link_start;
        for lane in &mut lanes {
            lane.body[link] = reserve(&mut next, lane.plan.steps[split - 1].out.len());
            let mut front_end = shared;
            place(&mut lane.front, &mut front_end);
            batch.size = batch.size.max(front_end);
            let steps = live.map_or(&lane.plan.steps[..split], |f| f.steps.as_ref());
            for (i, mut step) in steps.iter().copied().enumerate().skip(1) {
                let mut op = if let Some(front) = live.filter(|_| i + 1 == split) {
                    // Both encoders finish with a row-wise operation. Skip
                    // the overlap here so cached rows are never overwritten.
                    debug_assert!(matches!(step.op, Op::Linear { .. } | Op::Norm { .. }));
                    step.out.rows -= front.overlap;
                    step.x.rows -= front.overlap;
                    debug_assert_eq!(front.keep + step.out.rows, template.steps[i].out.rows);
                    let mut op = step.dispatch(&lane.front);
                    op.params[0] += (front.overlap * step.x.cols) as u32;
                    op.params[3] = (link_start + front.keep * step.out.cols) as u32;
                    op
                } else {
                    step.dispatch(&lane.front)
                };
                if i == 1 {
                    // One channel, 3×3 kernel, unit stride and a single
                    // frequency pad on each side in either architecture.
                    debug_assert!(matches!(
                        lane.plan.steps[0].op,
                        Op::Patches {
                            cin: 1,
                            step_t: 1,
                            step_f: 1,
                            pad: 1,
                            ..
                        }
                    ));
                    debug_assert!(matches!(step.op, Op::Linear { .. }));
                    op.name = "input_conv";
                    op.groups = (step.out.len().div_ceil(256) as u32, 1);
                    op.params[0] = lane.input as u32;
                    op.params[6] = lane.plan.steps[0].x.cols as u32;
                }
                if i + 1 == split && live.is_none() {
                    op.params[3] = lane.body[lane.link] as u32;
                }
                batch.add(std::iter::once(op));
            }
        }
        batch.size = batch.size.max(end);
        for i in split..template.steps.len() {
            let mut step = template.steps[i];
            if live.is_some() && step.out.id == link {
                // The allocator will not reuse a slot until its last read.
                bases[link] = replacement;
            }
            let mut next = bases[step.out.id];
            for lane in &mut lanes {
                let out = lane.plan.steps[i].out;
                lane.body[out.id] = reserve(&mut next, out.len());
            }
            if across_windows(step.op) {
                // Per-row operations see one contiguous input and output.
                // Keep independent bounds for any operation that may trim,
                // pad or read across time, including the final Zapformer RMS.
                step.out.rows = (next - bases[step.out.id]) / step.out.cols;
                step.x.rows = step.out.rows;
                batch.add(std::iter::once(step.dispatch(&bases)));
                continue;
            }
            batch.add(
                lanes
                    .iter()
                    .map(|lane| lane.plan.steps[i].dispatch(&lane.body)),
            );
        }
        for lane in &lanes {
            let output = lane.plan.output();
            batch.outputs.push((lane.body[output.id], output.len()));
        }
        batch
    }

    fn add(&mut self, ops: impl Iterator<Item = Dispatch>) {
        let mut kernel = Kernel {
            name: "",
            groups: [0; 3],
        };
        let base = self.program.len() * self.stride;
        for (z, op) in ops.enumerate() {
            debug_assert!(z == 0 || kernel.name == op.name);
            debug_assert!((z + 1) * PARAM_BYTES <= self.stride);
            let offset = base + z * PARAM_BYTES;
            self.uniforms[offset..offset + PARAM_BYTES]
                .copy_from_slice(bytemuck::cast_slice(&op.params));
            kernel.name = op.name;
            kernel.groups[0] = kernel.groups[0].max(op.groups.0);
            kernel.groups[1] = kernel.groups[1].max(op.groups.1);
            kernel.groups[2] += 1;
        }
        self.program.push(kernel);
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
impl Batch {
    // The compact CUDA graph has smaller activations. Keep each window's
    // convolutions independent and pack every row-wise operation, including
    // the front end, into a single contiguous matrix. No temporal padding.
    pub(super) fn packed_front(plans: &[Plan]) -> Self {
        let count = plans.len();
        let template = &plans[0];
        let n = template.steps.len() - 1;
        let stride = PARAM_BYTES * count;
        let mut batch = Self {
            program: Vec::with_capacity(n),
            uniforms: vec![0; n * stride],
            stride,
            size: 0,
            outputs: Vec::with_capacity(count),
        };
        let mut bindings = vec![vec![0; template.sizes.len()]; count];
        let mut bases = vec![0usize; template.sizes.len()];
        for i in 1..=n {
            let dst = template.steps[i].out.id;
            let size = plans
                .iter()
                .map(|plan| plan.steps[i].out.len())
                .sum::<usize>();
            bases[dst] = bases[dst].max(size);
        }
        let input = plans
            .iter()
            .map(|p| reserve(&mut batch.size, p.steps[0].x.len()))
            .collect::<Vec<_>>();
        place(&mut bases, &mut batch.size);
        for i in 1..=n {
            let mut step = template.steps[i];
            let base = bases[step.out.id];
            let mut offset = base;
            for (p, slots) in plans.iter().zip(&mut bindings) {
                slots[step.out.id] = reserve(&mut offset, p.steps[i].out.len());
            }
            if i == 1 {
                batch.add(
                    plans
                        .iter()
                        .zip(&bindings)
                        .zip(&input)
                        .map(|((plan, slots), &at)| {
                            let mut op = plan.steps[1].dispatch(slots);
                            op.name = "input_conv";
                            op.groups = (plan.steps[1].out.len().div_ceil(256) as u32, 1);
                            op.params[0] = at as u32;
                            op.params[6] = plan.steps[0].x.cols as u32;
                            op
                        }),
                );
            } else if across_windows(step.op) {
                step.out.rows = (offset - base) / step.out.cols;
                step.x.rows = step.out.rows;
                batch.add(std::iter::once(step.dispatch(&bases)));
            } else {
                batch.add(
                    plans
                        .iter()
                        .zip(&bindings)
                        .map(|(p, s)| p.steps[i].dispatch(s)),
                );
            }
        }
        for (p, slots) in plans.iter().zip(&bindings) {
            let out = p.output();
            batch.outputs.push((slots[out.id], out.len()));
        }
        batch
    }
}
