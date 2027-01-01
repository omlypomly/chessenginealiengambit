//! Transposition table: remembers searched positions, keyed by hash.
//!
//! All search threads share it without locks. Each slot is two words, and the first is the
//! key mixed with the second, so a slot half-written by another thread fails to match.

use crate::board::Move;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    None,
    Upper,
    Lower,
    Exact,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Entry {
    pub mv: Move,
    pub score: i16,
    pub depth: u8,
    pub bound: Bound,
    age: u8,
}

impl Entry {
    fn pack(self) -> u64 {
        self.mv.0 as u64
            | (self.score as u16 as u64) << 16
            | (self.depth as u64) << 32
            | (self.bound as u64) << 40
            | (self.age as u64) << 48
    }

    fn unpack(data: u64) -> Self {
        Entry {
            mv: Move(data as u16),
            score: (data >> 16) as i16,
            depth: (data >> 32) as u8,
            bound: match data >> 40 & 3 {
                0 => Bound::None,
                1 => Bound::Upper,
                2 => Bound::Lower,
                _ => Bound::Exact,
            },
            age: (data >> 48) as u8,
        }
    }
}

#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

pub struct Table {
    slots: Vec<Slot>,
    age: AtomicU8,
}

impl Table {
    pub fn new(megabytes: usize) -> Self {
        let count = ((megabytes << 20) / std::mem::size_of::<Slot>()).max(1);
        Table {
            slots: std::iter::repeat_with(Slot::default).take(count).collect(),
            age: AtomicU8::new(0),
        }
    }

    pub fn clear(&self) {
        for slot in &self.slots {
            slot.check.store(0, Relaxed);
            slot.data.store(0, Relaxed);
        }
    }

    pub fn new_search(&self) {
        self.age.fetch_add(1, Relaxed);
    }

    #[inline]
    fn slot(&self, key: u64) -> &Slot {
        &self.slots[((key as u128 * self.slots.len() as u128) >> 64) as usize]
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let slot = self.slot(key);
        let data = slot.data.load(Relaxed);
        let entry = Entry::unpack(data);
        (slot.check.load(Relaxed) ^ data == key && entry.bound != Bound::None).then_some(entry)
    }

    pub fn store(&self, key: u64, mut mv: Move, score: i32, depth: i32, bound: Bound) {
        let slot = self.slot(key);
        let old_data = slot.data.load(Relaxed);
        let old = Entry::unpack(old_data);
        let age = self.age.load(Relaxed);
        // Keep deeper results from this search, unless the new one is exact.
        if old.age == age && bound != Bound::Exact && depth + 3 < old.depth as i32 {
            return;
        }
        if mv == Move::NULL && slot.check.load(Relaxed) ^ old_data == key {
            mv = old.mv;
        }
        let data =
            Entry { mv, score: score as i16, depth: depth.max(0) as u8, bound, age }.pack();
        slot.check.store(key ^ data, Relaxed);
        slot.data.store(data, Relaxed);
    }

    /// How full the table is with entries from this search, in thousandths.
    pub fn permille(&self) -> usize {
        let sample = &self.slots[..self.slots.len().min(1000)];
        let age = self.age.load(Relaxed);
        let used = sample
            .iter()
            .map(|s| Entry::unpack(s.data.load(Relaxed)))
            .filter(|e| e.bound != Bound::None && e.age == age)
            .count();
        used * 1000 / sample.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_survive_packing() {
        let table = Table::new(1);
        table.new_search();
        for (key, score, bound) in
            [(u64::MAX / 3, -29_990, Bound::Upper), (12345, 7, Bound::Exact), (0, 0, Bound::Lower)]
        {
            table.store(key, Move(0xABCD), score, 127, bound);
            let e = table.probe(key).unwrap();
            assert_eq!((e.mv, e.score as i32, e.depth, e.bound), (Move(0xABCD), score, 127, bound));
            assert_eq!(table.probe(key ^ 1), None);
        }
    }
}
