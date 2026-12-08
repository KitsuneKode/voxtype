//! WAV files read as the 16 kHz mono samples every engine takes, for
//! `voxtype transcribe` and the daemon's file service
//! ([`crate::transcribe_service`]).

use std::io::Read;

/// Every sample of `reader`, as f32 and mixed down to mono, at the file's
/// own rate.
pub fn mono_samples<R: Read>(reader: hound::WavReader<R>) -> Vec<f32> {
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample.clamp(1, 32) - 1)) as f32;
            reader
                .into_samples::<i32>()
                .filter_map(|s| s.ok())
                .map(|s| s as f32 / max_val)
                .collect()
        }
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .filter_map(|s| s.ok())
            .collect(),
    };
    if spec.channels > 1 {
        samples
            .chunks(spec.channels as usize)
            .map(|chunk| chunk.iter().sum::<f32>() / chunk.len() as f32)
            .collect()
    } else {
        samples
    }
}

/// `samples` at `rate` brought to 16 kHz.
pub fn to_16k(samples: Vec<f32>, rate: u32) -> Vec<f32> {
    if rate == 16_000 {
        samples
    } else {
        crate::audio::resampler::resample_buffer(&samples, rate, 16_000)
    }
}

/// How long the audio `reader` holds, by its header, in seconds.
pub fn header_secs<R: Read>(reader: &hound::WavReader<R>) -> f64 {
    let rate = reader.spec().sample_rate;
    if rate == 0 {
        return f64::INFINITY;
    }
    f64::from(reader.duration()) / f64::from(rate)
}

/// A whole WAV as 16 kHz mono.
pub fn read_16k_mono<R: Read>(reader: hound::WavReader<R>) -> Vec<f32> {
    let rate = reader.spec().sample_rate;
    to_16k(mono_samples(reader), rate)
}

#[cfg(test)]
pub(crate) fn write_test_wav(path: &std::path::Path, rate: u32, channels: u16, secs: f32) {
    let spec = hound::WavSpec {
        channels,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    let frames = (rate as f32 * secs) as usize;
    for i in 0..frames {
        let v = ((i as f32 * 0.05).sin() * 8000.0) as i16;
        for _ in 0..channels {
            writer.write_sample(v).unwrap();
        }
    }
    writer.finalize().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_48k_comes_out_mono_16k() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.wav");
        write_test_wav(&path, 48_000, 2, 1.0);
        let reader = hound::WavReader::open(&path).unwrap();
        assert!((header_secs(&reader) - 1.0).abs() < 1e-6);
        let samples = read_16k_mono(reader);
        assert!(
            (samples.len() as i64 - 16_000).abs() <= 16,
            "{}",
            samples.len()
        );
        assert!(samples.iter().all(|s| s.abs() <= 1.0));
    }
}
