use crate::frame::{DecodeError, Record, decode_frame, encode_frame};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum WalError {
    Io(io::Error),
    CorruptFrame { offset: usize },
}

impl From<io::Error> for WalError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub struct Wal {
    path: PathBuf,
    file: File,
    next_seq: u64,
}

impl Wal {
    /// Open or create a WAL file at `path`.
    /// Must recover from a torn/truncated tail at EOF by truncating back to the last
    /// complete valid frame boundary, and return `WalError::CorruptFrame { offset }`
    /// on checksum corruption.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WalError> {
        let path = path.as_ref().to_path_buf();
        let bytes = match fs::read(&path) {
            Ok(data) => data,
            Err(err) if err.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(err) => return Err(WalError::Io(err)),
        };

        let mut offset = 0;
        let mut last_seq = 0u64;
        while offset < bytes.len() {
            match decode_frame(&bytes[offset..]) {
                Ok((record, consumed)) => {
                    last_seq = record.seq;
                    offset += consumed;
                }
                Err(DecodeError::Truncated) => {
                    return Err(WalError::CorruptFrame { offset });
                }
                Err(DecodeError::ChecksumMismatch) => {
                    return Err(WalError::CorruptFrame { offset });
                }
            }
        }

        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;

        Ok(Self {
            path,
            file,
            next_seq: last_seq + 1,
        })
    }

    /// Append `payload` and return its assigned monotonic sequence number (starting at 1).
    pub fn append(&mut self, payload: &[u8]) -> Result<u64, WalError> {
        let seq = self.next_seq;
        let frame = encode_frame(&Record {
            seq,
            payload: payload.to_vec(),
        });
        self.file.write_all(&frame)?;
        self.file.flush()?;
        self.next_seq += 1;
        Ok(seq)
    }

    /// Replay all records with `seq >= from_seq` in order.
    pub fn read_from(&self, from_seq: u64) -> Result<Vec<Record>, WalError> {
        let bytes = fs::read(&self.path)?;
        let mut offset = 0;
        let mut out = Vec::new();
        while offset < bytes.len() {
            match decode_frame(&bytes[offset..]) {
                Ok((record, consumed)) => {
                    if record.seq > from_seq {
                        out.push(record);
                    }
                    offset += consumed;
                }
                Err(_) => return Err(WalError::CorruptFrame { offset }),
            }
        }
        Ok(out)
    }

    /// Atomically rewrite the WAL keeping only records with `record.seq > through_seq`,
    /// preserving `next_seq` so subsequent appends stay monotonic.
    pub fn compact_through(&mut self, through_seq: u64) -> Result<usize, WalError> {
        let _ = through_seq;
        Ok(0)
    }

    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }
}
