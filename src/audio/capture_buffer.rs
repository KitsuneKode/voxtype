//! Only an active take owns a resampler and a streaming tap. Between takes
//! keep mono device-rate samples so even a resampler delay line cannot hold
//! more ambient sound than the configured pre-roll.

use super::resampler::{resample_buffer, StreamResampler};
use std::collections::VecDeque;
use tokio::sync::mpsc;

/// Device samples that were exactly zero since a take started, until its
/// first sample of sound. A working microphone is never digitally silent
/// for long; a stream that a sound server stopped feeding is.
#[derive(Debug, Default)]
pub(super) struct DigitalSilence {
    zeros: usize,
    sound: bool,
}

impl DigitalSilence {
    fn feed(&mut self, mono: &[f32]) {
        if self.sound {
            return;
        }
        match mono.iter().position(|&s| s != 0.0) {
            Some(at) => {
                self.zeros += at;
                self.sound = true;
            }
            None => self.zeros += mono.len(),
        }
    }
}

pub(super) enum CaptureBuffer {
    Recording {
        samples: Vec<f32>,
        tx: mpsc::Sender<Vec<f32>>,
        resampler: Option<Box<StreamResampler>>,
        silence: DigitalSilence,
    },
    Warm {
        ring: VecDeque<f32>,
        limit: usize,
    },
    Closed,
}

impl CaptureBuffer {
    pub(super) fn start(&mut self, tx: mpsc::Sender<Vec<f32>>, source: u32, target: u32) -> usize {
        let prefix = match self {
            Self::Warm { ring, .. } => resample_buffer(ring.make_contiguous(), source, target),
            _ => Vec::new(),
        };
        let len = prefix.len();
        if len > 0 {
            let _ = tx.try_send(prefix.clone());
        }
        let resampler = (source != target)
            .then(|| {
                StreamResampler::new(source, target)
                    .inspect_err(|e| {
                        tracing::error!("{e}; capture will run without rate conversion")
                    })
                    .ok()
            })
            .flatten()
            .map(Box::new);
        *self = Self::Recording {
            samples: prefix,
            tx,
            resampler,
            silence: DigitalSilence::default(),
        };
        len
    }

    /// Device samples of exact zeros this take has delivered with no sound
    /// yet, or `None` once it delivered sound (or is not recording).
    pub(super) fn digital_silence(&self) -> Option<usize> {
        match self {
            Self::Recording { silence, .. } if !silence.sound => Some(silence.zeros),
            _ => None,
        }
    }

    pub(super) fn push(&mut self, mono: Vec<f32>) {
        match self {
            Self::Recording {
                samples,
                tx,
                resampler,
                silence,
            } => {
                silence.feed(&mono);
                let chunk = match resampler {
                    Some(r) => r.push(&mono),
                    None => mono,
                };
                samples.extend_from_slice(&chunk);
                let _ = tx.try_send(chunk);
            }
            Self::Warm { ring, limit } => {
                let tail = &mono[mono.len().saturating_sub(*limit)..];
                ring.drain(..ring.len().saturating_sub(*limit - tail.len()));
                ring.extend(tail);
            }
            Self::Closed => {}
        }
    }

    pub(super) fn drain(&mut self) -> Vec<f32> {
        match self {
            Self::Recording { samples, .. } => std::mem::take(samples),
            _ => Vec::new(),
        }
    }

    pub(super) fn captured_since(&self, from: usize, at_most: usize) -> Option<(usize, Vec<f32>)> {
        match self {
            Self::Recording { samples, .. } => {
                let total = samples.len();
                let from = from.max(total.saturating_sub(at_most)).min(total);
                Some((total, samples[from..].to_vec()))
            }
            _ => None,
        }
    }

    pub(super) fn stop(&mut self, warm_limit: Option<usize>) -> Vec<f32> {
        let next = warm_limit.map_or(Self::Closed, |limit| Self::Warm {
            ring: VecDeque::new(),
            limit,
        });
        match std::mem::replace(self, next) {
            Self::Recording {
                mut samples,
                mut resampler,
                ..
            } => {
                if let Some(r) = resampler.as_mut() {
                    samples.extend(r.flush());
                }
                samples
            }
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn warm_ring_is_bounded_and_feeds_batch_and_streaming_once() {
        let mut b = CaptureBuffer::Closed;
        b.stop(Some(3));
        for chunk in [vec![1., 2.], vec![3., 4.], vec![5., 6., 7., 8.], vec![9.]] {
            b.push(chunk);
        }
        let (tx, mut rx) = mpsc::channel(4);
        assert_eq!(b.start(tx, 16000, 16000), 3);
        b.push(vec![10.]);
        assert_eq!(rx.try_recv().unwrap(), [7., 8., 9.]);
        assert_eq!(rx.try_recv().unwrap(), [10.]);
        assert_eq!(b.stop(Some(3)), [7., 8., 9., 10.]);
        b.push(vec![11.]);
        b.stop(None);
        let (tx, _) = mpsc::channel(1);
        assert_eq!(b.start(tx, 16000, 16000), 0);
    }

    /// Without a warm window a take is exactly its chunks, in the buffer
    /// and on the streaming channel alike, and nothing outlives its stop.
    #[test]
    fn a_cold_take_is_exactly_what_was_captured() {
        let mut b = CaptureBuffer::Closed;
        b.push(vec![9., 9.]);
        let (tx, mut rx) = mpsc::channel(4);
        assert_eq!(b.start(tx, 16000, 16000), 0);
        b.push(vec![1., 2.]);
        b.push(vec![3.]);
        assert_eq!(rx.try_recv().unwrap(), [1., 2.]);
        assert_eq!(rx.try_recv().unwrap(), [3.]);
        assert!(rx.try_recv().is_err());
        assert_eq!(b.stop(None), [1., 2., 3.]);
        b.push(vec![4.]);
        assert!(matches!(b, CaptureBuffer::Closed));
    }

    /// A release tail reads the take while it records without draining it.
    #[test]
    fn captured_since_copies_without_draining() {
        let mut b = CaptureBuffer::Closed;
        assert_eq!(b.captured_since(0, 10), None);
        let (tx, _rx) = mpsc::channel(4);
        b.start(tx, 16000, 16000);
        b.push(vec![1., 2., 3., 4.]);
        assert_eq!(b.captured_since(0, 2), Some((4, vec![3., 4.])));
        b.push(vec![5.]);
        assert_eq!(b.captured_since(4, usize::MAX), Some((5, vec![5.])));
        assert_eq!(b.captured_since(9, usize::MAX), Some((5, vec![])));
        assert_eq!(b.stop(None), [1., 2., 3., 4., 5.]);
    }

    #[test]
    fn digital_silence_counts_zeros_until_the_first_sound() {
        let mut b = CaptureBuffer::Closed;
        assert_eq!(b.digital_silence(), None);
        b.stop(Some(4));
        b.push(vec![0.5; 4]);
        let (tx, _rx) = mpsc::channel(8);
        b.start(tx, 16000, 16000);
        assert_eq!(
            b.digital_silence(),
            Some(0),
            "the warm pre-roll does not count"
        );
        b.push(vec![0.0; 3]);
        b.push(vec![0.0; 2]);
        assert_eq!(b.digital_silence(), Some(5));
        b.push(vec![0.0, 0.001, 0.0]);
        assert_eq!(b.digital_silence(), None, "a quiet sample is sound");
        b.push(vec![0.0; 100]);
        assert_eq!(b.digital_silence(), None);
        let (tx, _rx) = mpsc::channel(8);
        b.start(tx, 16000, 16000);
        assert_eq!(b.digital_silence(), Some(0), "every take starts over");
    }

    /// At a real device rate the ring holds the last `pre_roll_ms` of what
    /// the microphone heard and nothing older: a second of a ramp from 0 to
    /// 1, warm at 48 kHz with 250 ms of pre-roll, resumes as 250 ms at
    /// 16 kHz whose level averages the ramp's last quarter.
    #[test]
    fn the_pre_roll_is_the_last_pre_roll_ms_at_the_device_rate() {
        let (rate, pre_roll_ms) = (48000usize, 250usize);
        let mut b = CaptureBuffer::Closed;
        b.stop(Some(rate * pre_roll_ms / 1000));
        let ramp: Vec<f32> = (0..rate).map(|i| i as f32 / rate as f32).collect();
        for callback in ramp.chunks(480) {
            b.push(callback.to_vec());
        }
        let (tx, mut rx) = mpsc::channel(4);
        let prefix = b.start(tx, rate as u32, 16000);
        assert!(
            (3900..=4100).contains(&prefix),
            "250 ms at 16 kHz, give or take the resampler: {prefix}"
        );
        let sent = rx.try_recv().unwrap();
        assert_eq!(sent.len(), prefix);
        let middle = &sent[200..sent.len() - 200];
        let mean = middle.iter().sum::<f32>() / middle.len() as f32;
        assert!((mean - 0.875).abs() < 0.02, "the last quarter: {mean}");
        assert!(
            middle.iter().all(|&s| s > 0.7),
            "nothing from before the last 250 ms"
        );
    }

    /// A cancel stops the take's capture like any stop. Nothing the take
    /// recorded is left for the next take's pre-roll: a take right after
    /// it starts with none, and one later starts with only what came after
    /// the cancel.
    #[test]
    fn a_cancelled_take_never_reaches_the_next_pre_roll() {
        let mut b = CaptureBuffer::Closed;
        b.stop(Some(4));
        let (tx, _rx) = mpsc::channel(8);
        b.start(tx, 16000, 16000);
        b.push(vec![9.0; 6]);
        assert_eq!(b.stop(Some(4)), [9.0; 6], "the cancelled take, once");
        let (tx, mut rx) = mpsc::channel(8);
        assert_eq!(b.start(tx, 16000, 16000), 0, "no pre-roll right away");
        assert!(rx.try_recv().is_err());
        b.push(vec![9.0; 2]);
        b.stop(Some(4));
        b.push(vec![1.0, 2.0]);
        let (tx, mut rx) = mpsc::channel(8);
        assert_eq!(b.start(tx, 16000, 16000), 2);
        assert_eq!(rx.try_recv().unwrap(), [1.0, 2.0], "only what came after");
    }

    #[test]
    fn warm_ring_with_zero_pre_roll_retains_nothing() {
        let mut b = CaptureBuffer::Closed;
        b.stop(Some(0));
        b.push(vec![1., 2., 3.]);
        let (tx, mut rx) = mpsc::channel(4);
        assert_eq!(b.start(tx, 16000, 16000), 0);
        b.push(vec![4., 5.]);
        assert_eq!(rx.try_recv().unwrap(), [4., 5.]);
        assert_eq!(b.stop(None), [4., 5.]);
    }
}
