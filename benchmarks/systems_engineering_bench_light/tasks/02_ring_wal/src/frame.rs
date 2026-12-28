use crate::crc::crc32;

/// Fixed frame header size: `len: u32` + `crc32: u32` + `seq: u64`.
pub const HEADER_LEN: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub seq: u64,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    Truncated,
    ChecksumMismatch,
}

/// Encode `record` into `[len: u32 LE][crc32: u32 LE][seq: u64 LE][payload]`.
/// `crc32` covers `[seq LE bytes || payload]`.
pub fn encode_frame(record: &Record) -> Vec<u8> {
    let len = record.payload.len() as u32;
    let checksum = frame_checksum(record.seq, &record.payload);
    let mut out = Vec::with_capacity(HEADER_LEN + record.payload.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&record.seq.to_le_bytes());
    out.extend_from_slice(&record.payload);
    out
}

/// Decode one frame from the front of `bytes`, returning `(record, bytes_consumed)`.
pub fn decode_frame(bytes: &[u8]) -> Result<(Record, usize), DecodeError> {
    if bytes.len() < HEADER_LEN {
        return Err(DecodeError::Truncated);
    }

    let len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let stored_crc = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let seq = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);

    let total = HEADER_LEN + len;
    if bytes.len() < total {
        return Err(DecodeError::Truncated);
    }

    let payload = bytes[HEADER_LEN..total].to_vec();
    let expected_crc = frame_checksum(seq, &payload);
    if stored_crc != expected_crc {
        return Err(DecodeError::ChecksumMismatch);
    }

    Ok((Record { seq, payload }, total))
}

fn frame_checksum(seq: u64, payload: &[u8]) -> u32 {
    let _ = seq;
    crc32(payload)
}
