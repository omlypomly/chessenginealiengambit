//! Transposition table: remembers searched positions, keyed by hash.

use crate::board::Move;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    None,
    Upper,
    Lower,
    Exact,
}

#[derive(Clone, Copy)]
pub struct Entry {
    key: u64,
    pub mv: Move,
    pub score: i16,
    pub depth: u8,
    pub bound: Bound,
    age: u8,
}

const EMPTY: Entry =
    Entry { key: 0, mv: Move::NULL, score: 0, depth: 0, bound: Bound::None, age: 0 };

pub struct Table {
    entries: Vec<Entry>,
    age: u8,
}

impl Table {
    pub fn new(megabytes: usize) -> Self {
        let count = (megabytes << 20) / std::mem::size_of::<Entry>();
        Table { entries: vec![EMPTY; count.max(1)], age: 0 }
    }

    pub fn clear(&mut self) {
        self.entries.fill(EMPTY);
    }

    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }

    #[inline]
    fn index(&self, key: u64) -> usize {
        ((key as u128 * self.entries.len() as u128) >> 64) as usize
    }

    #[inline]
    pub fn probe(&self, key: u64) -> Option<Entry> {
        let e = self.entries[self.index(key)];
        (e.key == key && e.bound != Bound::None).then_some(e)
    }

    pub fn store(&mut self, key: u64, mut mv: Move, score: i32, depth: i32, bound: Bound) {
        let i = self.index(key);
        let old = &mut self.entries[i];
        let same = old.key == key;
        // Keep deeper results from this search, unless the new one is exact.
        if old.age == self.age && bound != Bound::Exact && depth + 3 < old.depth as i32 {
            return;
        }
        if mv == Move::NULL && same {
            mv = old.mv;
        }
        *old = Entry { key, mv, score: score as i16, depth: depth.max(0) as u8, bound, age: self.age };
    }

    /// How full the table is with entries from this search, in thousandths.
    pub fn permille(&self) -> usize {
        let sample = &self.entries[..self.entries.len().min(1000)];
        let used = sample.iter().filter(|e| e.bound != Bound::None && e.age == self.age).count();
        used * 1000 / sample.len()
    }
}
