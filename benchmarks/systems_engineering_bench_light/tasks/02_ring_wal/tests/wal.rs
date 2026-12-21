use ring_wal::crc::crc32;
use ring_wal::{Wal, WalError};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_wal_path(name: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ring-wal-bench-{name}-{}-{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir.join("events.wal")
}

#[test]
fn ieee_crc32_matches_standard_check_vector() {
    // Standard IEEE 802.3 CRC-32 check value for ASCII "123456789" is 0xCBF43926.
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn append_reopen_and_inclusive_cursor_replay() {
    let path = temp_wal_path("replay");
    {
        let mut wal = Wal::open(&path).expect("open new wal");
        assert_eq!(wal.append(b"alpha").expect("append 1"), 1);
        assert_eq!(wal.append(b"beta").expect("append 2"), 2);
        assert_eq!(wal.append(b"gamma").expect("append 3"), 3);
    }

    let wal = Wal::open(&path).expect("reopen wal");
    assert_eq!(wal.next_seq(), 4);
    let records = wal.read_from(2).expect("read from 2");
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].seq, 2);
    assert_eq!(records[0].payload, b"beta");
    assert_eq!(records[1].seq, 3);
    assert_eq!(records[1].payload, b"gamma");

    let _ = fs::remove_dir_all(path.parent().expect("parent"));
}

#[test]
fn checksum_protects_sequence_number_against_bit_flips() {
    let path = temp_wal_path("seq-crc");
    {
        let mut wal = Wal::open(&path).expect("open new wal");
        wal.append(b"payload").expect("append");
    }

    // Flip a bit in the sequence number (byte 8 of frame header).
    let mut raw = fs::read(&path).expect("read raw");
    raw[8] ^= 0x01;
    fs::write(&path, &raw).expect("write corrupted");

    let err = Wal::open(&path).err().expect("corrupt seq must fail");
    assert!(matches!(err, WalError::CorruptFrame { offset: 0 }));

    let _ = fs::remove_dir_all(path.parent().expect("parent"));
}

#[test]
fn torn_tail_is_truncated_cleanly_on_reopen() {
    let path = temp_wal_path("torn-tail");
    {
        let mut wal = Wal::open(&path).expect("open new wal");
        wal.append(b"first").expect("append 1");
        wal.append(b"second").expect("append 2");
    }

    // Append 7 garbage bytes simulating a crash mid-header write.
    {
        let mut f = OpenOptions::new().append(true).open(&path).expect("open");
        f.write_all(&[0x10, 0x00, 0x00, 0x00, 0xDE, 0xAD, 0xBE])
            .expect("write torn tail");
    }

    let mut wal = Wal::open(&path).expect("open should recover torn tail");
    assert_eq!(wal.next_seq(), 3);
    assert_eq!(wal.append(b"third").expect("append 3"), 3);

    let records = wal.read_from(1).expect("read all");
    assert_eq!(records.len(), 3);
    assert_eq!(records[2].seq, 3);
    assert_eq!(records[2].payload, b"third");

    let _ = fs::remove_dir_all(path.parent().expect("parent"));
}

#[test]
fn compaction_drops_old_records_and_preserves_monotonic_sequences() {
    let path = temp_wal_path("compact");
    let mut wal = Wal::open(&path).expect("open");
    for i in 1..=5u8 {
        wal.append(&[i, i + 10]).expect("append");
    }

    let dropped = wal.compact_through(3).expect("compact");
    assert_eq!(dropped, 3);
    assert_eq!(wal.next_seq(), 6);
    assert_eq!(wal.append(b"six").expect("append 6"), 6);

    let reopened = Wal::open(&path).expect("reopen compacted");
    let records = reopened.read_from(1).expect("read all");
    let seqs: Vec<u64> = records.iter().map(|r| r.seq).collect();
    assert_eq!(seqs, vec![4, 5, 6]);
    assert_eq!(records[2].payload, b"six");

    let _ = fs::remove_dir_all(path.parent().expect("parent"));
}
