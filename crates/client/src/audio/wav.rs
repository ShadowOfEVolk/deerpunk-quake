//! Minimal RIFF/WAV decode for the PAK's PCM sounds (8/16-bit, mono/stereo).

/// Decoded WAV: interleaved f32 samples in -1..1 (1 = mono, 2 = stereo).
#[derive(Debug)]
pub struct Wav {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
}

pub fn decode(bytes: &[u8]) -> Result<Wav, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // format, channels, rate, bits
    let mut data: Option<(usize, usize)> = None; // offset, length
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let start = pos + 8;
        match &bytes[pos..pos + 4] {
            b"fmt " if size >= 16 => {
                fmt = Some((
                    u16::from_le_bytes([bytes[start], bytes[start + 1]]),
                    u16::from_le_bytes([bytes[start + 2], bytes[start + 3]]),
                    u32::from_le_bytes([
                        bytes[start + 4],
                        bytes[start + 5],
                        bytes[start + 6],
                        bytes[start + 7],
                    ]),
                    u16::from_le_bytes([bytes[start + 14], bytes[start + 15]]),
                ));
            }
            b"data" => data = Some((start, size)),
            _ => {}
        }
        pos = start + size + (size & 1); // chunks are word-aligned
    }

    let (format, channels, rate, bits) = fmt.ok_or("missing fmt chunk")?;
    if format != 1 {
        return Err(format!("unsupported WAV format {format} (PCM only)"));
    }
    if channels != 1 && channels != 2 {
        return Err(format!("unsupported WAV channel count {channels}"));
    }
    let (dstart, dlen) = data.ok_or("missing data chunk")?;
    let dlen = dlen.min(bytes.len().saturating_sub(dstart));

    let mut samples = Vec::with_capacity(dlen);
    match bits {
        8 => {
            // Unsigned 8-bit PCM.
            for &b in &bytes[dstart..dstart + dlen] {
                samples.push((b as f32 - 128.0) / 128.0);
            }
        }
        16 => {
            if dlen % 2 != 0 {
                return Err("truncated 16-bit WAV data".into());
            }
            for pair in bytes[dstart..dstart + dlen].chunks_exact(2) {
                let v = i16::from_le_bytes([pair[0], pair[1]]);
                samples.push(v as f32 / 32768.0);
            }
        }
        other => return Err(format!("unsupported WAV bit depth {other} (8/16 PCM only)")),
    }
    Ok(Wav {
        sample_rate: rate.max(1),
        channels: channels as usize,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn riff(chunks: &[(&[u8], &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (id, payload) in chunks {
            body.extend_from_slice(id);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            if payload.len() % 2 == 1 {
                body.push(0); // word alignment
            }
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&body);
        out
    }

    fn fmt_chunk(channels: u16, rate: u32, bits: u16) -> Vec<u8> {
        let mut c = Vec::with_capacity(16);
        c.extend_from_slice(&1u16.to_le_bytes()); // PCM
        c.extend_from_slice(&channels.to_le_bytes());
        c.extend_from_slice(&rate.to_le_bytes());
        c.extend_from_slice(&(rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        c.extend_from_slice(&(bits as u16 / 8 * channels).to_le_bytes());
        c.extend_from_slice(&bits.to_le_bytes());
        c
    }

    #[test]
    fn decodes_8bit_mono() {
        let data = [128u8, 0, 255, 160];
        let wav = decode(&riff(&[
            (b"fmt ".as_slice(), fmt_chunk(1, 11025, 8).as_slice()),
            (b"data".as_slice(), data.as_slice()),
        ]))
        .unwrap();
        assert_eq!(wav.sample_rate, 11025);
        assert_eq!(wav.channels, 1);
        assert_eq!(wav.samples.len(), 4);
        assert_eq!(wav.samples[0], 0.0); // 128 → silence
        assert_eq!(wav.samples[1], -1.0); // 0 → full negative
        assert!((wav.samples[2] - 0.9921875).abs() < 1e-6); // 255 → ~+1
    }

    #[test]
    fn decodes_16bit_stereo_interleaved() {
        let data = [0u8, 0, 0, 0, 0x00, 0x40, 0x00, 0xc0]; // 0, 0, +16384, -16384
        let wav = decode(&riff(&[
            (b"fmt ".as_slice(), fmt_chunk(2, 22050, 16).as_slice()),
            (b"data".as_slice(), data.as_slice()),
        ]))
        .unwrap();
        assert_eq!(wav.channels, 2);
        assert_eq!(wav.samples, vec![0.0, 0.0, 0.5, -0.5]);
    }

    #[test]
    fn tolerates_unknown_chunk_between_fmt_and_data() {
        let fact = 4u32.to_le_bytes();
        let wav = decode(&riff(&[
            (b"fmt ".as_slice(), fmt_chunk(1, 8000, 8).as_slice()),
            (b"fact".as_slice(), fact.as_slice()),
            (b"data".as_slice(), (&[128u8, 128]).as_slice()),
        ]))
        .unwrap();
        assert_eq!(wav.sample_rate, 8000);
        assert_eq!(wav.samples, vec![0.0, 0.0]);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(decode(b"").is_err());
        assert!(decode(b"RIFF\x10\x00\x00\x00AVI ").is_err());

        let good = riff(&[
            (b"fmt ".as_slice(), fmt_chunk(1, 11025, 8).as_slice()),
            (b"data".as_slice(), (&[128u8]).as_slice()),
        ]);
        let bad_fmt = {
            let mut w = good.clone();
            w[20] = 3; // format = IEEE float → unsupported
            w
        };
        let err = decode(&bad_fmt).unwrap_err();
        assert!(err.contains("format 3"), "unexpected error: {err}");

        let no_data = riff(&[(b"fmt ".as_slice(), fmt_chunk(1, 11025, 8).as_slice())]);
        assert!(decode(&no_data).unwrap_err().contains("data"));

        let trunc16 = riff(&[
            (b"fmt ".as_slice(), fmt_chunk(1, 11025, 16).as_slice()),
            (b"data".as_slice(), (&[0u8, 0, 1]).as_slice()),
        ]);
        assert!(decode(&trunc16).unwrap_err().contains("truncated"));
    }
}
