//! Alpha-beta search in the Stockfish style: iterative deepening, aspiration windows,
//! principal variation search, transposition table, null-move pruning, late move reductions,
//! reverse futility / futility / late-move / SEE pruning, razoring, singular extensions,
//! killer + counter-move + butterfly + continuation + capture histories, quiescence search.

use crate::board::*;
use crate::nnue::{self, Accumulator};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const MAX_PLY: usize = 128;

/// Smarter use of the clock ("setoption name tm_smart value 1"): move sooner when the best
/// move has stayed the same for several depths, think longer when it keeps changing or the
/// score is falling. On by default; 0 = always spend the same share of the budget.
pub static TM_SMART: AtomicU64 = AtomicU64::new(1);
pub const MAX_THREADS: usize = 8;
pub const INF: i32 = 32001;
pub const MATE: i32 = 32000;

/// Internal score at which the side ahead won half of Kiwibirdie's self-play games (measured on
/// 4.6M positions of generation 9 data). Displayed scores are rescaled so that this equals
/// +1.00, the same convention Stockfish uses, which makes the numbers comparable to other
/// engines. The search itself keeps using the raw scale.
pub const NORMALIZE_PAWN: i32 = 262;

/// Converts an internal (non-mate) score to display centipawns.
pub fn display_cp(score: i32) -> i32 {
    score * 100 / NORMALIZE_PAWN
}
pub const MATE_BOUND: i32 = MATE - 2 * MAX_PLY as i32;
const EVAL_NONE: i32 = 32002;

const B_NONE: u8 = 0;
const B_UPPER: u8 = 1;
const B_LOWER: u8 = 2;
const B_EXACT: u8 = 3;

#[derive(Clone, Copy)]
struct TTEntry {
    mv: u16,
    score: i16,
    eval: i16,
    depth: i8,
    bound: u8,
    /// The position has been searched as part of a principal variation.
    pv: bool,
}

/// Transposition table shared by all search threads. Each slot is two atomic words:
/// `key ^ data` and `data`. A slot torn by two threads writing at once fails the key
/// check on probe and is simply ignored, so no locking is needed.
///
/// Slots are grouped four to a cache line. In the original mode every position has exactly
/// one slot and a new position always overwrites what was there. In bucket mode
/// (`set_buckets(true)`) a position may use any of the four slots of its line, and the one
/// given up is the shallowest, oldest entry; entries carry the number of the search that
/// last used them. The top byte of an entry is: 2 bits bound, 1 bit "was on a principal
/// variation", 5 bits search number.
#[repr(C, align(64))]
struct Cluster([[AtomicU64; 2]; 4]);

pub struct TT {
    table: Vec<Cluster>,
    slots: usize,
    buckets: AtomicBool,
    age: AtomicU64,
}

#[inline(always)]
fn tt_decode(data: u64) -> TTEntry {
    TTEntry {
        mv: data as u16,
        score: (data >> 16) as i16,
        eval: (data >> 32) as i16,
        depth: (data >> 48) as i8,
        bound: (data >> 56) as u8 & 3,
        pv: (data >> 58) & 1 == 1,
    }
}

impl TT {
    pub fn new(mb: usize) -> TT {
        let n = (mb.max(1) * 1024 * 1024) / 64;
        TT {
            table: (0..n).map(|_| Cluster(std::array::from_fn(|_| [AtomicU64::new(0), AtomicU64::new(0)]))).collect(),
            slots: n * 4,
            buckets: AtomicBool::new(false),
            age: AtomicU64::new(0),
        }
    }
    pub fn clear(&self) {
        for c in &self.table {
            for e in &c.0 {
                e[0].store(0, Ordering::Relaxed);
                e[1].store(0, Ordering::Relaxed);
            }
        }
        self.age.store(0, Ordering::Relaxed);
    }
    pub fn set_buckets(&self, on: bool) {
        if self.buckets.swap(on, Ordering::Relaxed) != on {
            self.clear();
        }
    }
    /// Called once at the start of every search (bucket mode: entries from earlier searches
    /// become candidates for replacement).
    pub fn new_search(&self) {
        self.age.fetch_add(1, Ordering::Relaxed);
    }
    #[inline(always)]
    fn slot(&self, hash: u64) -> &[AtomicU64; 2] {
        let i = ((hash as u128 * self.slots as u128) >> 64) as usize;
        &self.table[i >> 2].0[i & 3]
    }
    #[inline(always)]
    fn cluster(&self, hash: u64) -> &Cluster {
        &self.table[((hash as u128 * self.table.len() as u128) >> 64) as usize]
    }
    /// Asks the processor to start loading this position's entry now, so that it has arrived
    /// from memory by the time the search looks it up a moment later.
    #[inline(always)]
    fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = if self.buckets.load(Ordering::Relaxed) {
                self.cluster(hash) as *const Cluster as *const i8
            } else {
                self.slot(hash) as *const [AtomicU64; 2] as *const i8
            };
            _mm_prefetch(p, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }
    #[inline(always)]
    fn probe(&self, hash: u64) -> Option<TTEntry> {
        if self.buckets.load(Ordering::Relaxed) {
            let age = self.age.load(Ordering::Relaxed) & 31;
            for slot in &self.cluster(hash).0 {
                let data = slot[1].load(Ordering::Relaxed);
                if slot[0].load(Ordering::Relaxed) ^ data == hash {
                    let e = tt_decode(data);
                    if e.bound == B_NONE {
                        return None;
                    }
                    if (data >> 59) != age {
                        // still in use: mark it as belonging to the current search
                        let fresh = (data & !(31 << 59)) | (age << 59);
                        slot[0].store(hash ^ fresh, Ordering::Relaxed);
                        slot[1].store(fresh, Ordering::Relaxed);
                    }
                    return Some(e);
                }
            }
            return None;
        }
        let slot = self.slot(hash);
        let data = slot[1].load(Ordering::Relaxed);
        if slot[0].load(Ordering::Relaxed) ^ data != hash {
            return None;
        }
        let e = tt_decode(data);
        if e.bound == B_NONE {
            None
        } else {
            Some(e)
        }
    }
    #[inline(always)]
    fn pack(mv: u16, score: i32, eval: i32, depth: i32, bound: u8, age: u64, pv: bool) -> u64 {
        mv as u64
            | ((score as i16 as u16 as u64) << 16)
            | ((eval.clamp(-32000, 32000) as i16 as u16 as u64) << 32)
            | ((depth.clamp(-128, 127) as i8 as u8 as u64) << 48)
            | ((bound as u64) << 56)
            | ((pv as u64) << 58)
            | (age << 59)
    }
    #[inline(always)]
    fn store(&self, hash: u64, mv: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool) {
        if self.buckets.load(Ordering::Relaxed) {
            let age = self.age.load(Ordering::Relaxed) & 31;
            let cl = &self.cluster(hash).0;
            // The slot already holding this position, else the least valuable one.
            let mut target = &cl[0];
            let mut worst = i32::MAX;
            let mut same_data = None;
            for slot in cl {
                let data = slot[1].load(Ordering::Relaxed);
                if slot[0].load(Ordering::Relaxed) ^ data == hash && data != 0 {
                    target = slot;
                    same_data = Some(data);
                    break;
                }
                let value = if (data >> 56) & 3 == B_NONE as u64 {
                    i32::MIN
                } else {
                    (data >> 48) as i8 as i32 - 8 * ((age.wrapping_sub(data >> 59)) & 31) as i32
                };
                if value < worst {
                    worst = value;
                    target = slot;
                }
            }
            if let Some(old) = same_data {
                let old_depth = (old >> 48) as i8 as i32;
                if !(bound == B_EXACT || depth + 4 > old_depth || (old >> 59) != age) {
                    return;
                }
            }
            let mv = match same_data {
                Some(old) if mv.is_none() => old as u16,
                _ => mv.0,
            };
            let data = Self::pack(mv, score, eval, depth, bound, age, pv);
            target[0].store(hash ^ data, Ordering::Relaxed);
            target[1].store(data, Ordering::Relaxed);
            return;
        }
        let slot = self.slot(hash);
        let old = slot[1].load(Ordering::Relaxed);
        let same = slot[0].load(Ordering::Relaxed) ^ old == hash;
        let old_depth = (old >> 48) as i8 as i32;
        if !same || bound == B_EXACT || depth + 4 > old_depth {
            let mv = if mv.is_none() && same { old as u16 } else { mv.0 };
            let data = Self::pack(mv, score, eval, depth, bound, 0, pv);
            slot[0].store(hash ^ data, Ordering::Relaxed);
            slot[1].store(data, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub depth: i32,
    pub soft_nodes: u64,
    pub hard_nodes: u64,
    pub soft_ms: u64,
    pub hard_ms: u64,
}

impl Limits {
    pub fn infinite() -> Limits {
        Limits {
            depth: MAX_PLY as i32 - 1,
            soft_nodes: u64::MAX,
            hard_nodes: u64::MAX,
            soft_ms: u64::MAX,
            hard_ms: u64::MAX,
        }
    }
    pub fn movetime(ms: u64) -> Limits {
        Limits { soft_ms: ms, hard_ms: ms, ..Limits::infinite() }
    }
}

/// A move whose accumulator update has been put off (lazy_acc): the positions before and
/// after it and the move itself; `null` marks a null move (the accumulator is just copied).
#[derive(Clone, Copy)]
struct Pending {
    pos: Position,
    child: Position,
    mv: Move,
    null: bool,
}

#[derive(Clone, Copy)]
struct Frame {
    eval: i32,
    mv: Move,
    piece: u8,
    excluded: Move,
}

pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
    pub pv: Vec<Move>,
}

pub struct Searcher {
    tt: Arc<TT>,
    /// Extra search threads (Lazy SMP): each is a full searcher sharing the hash table.
    helpers: Vec<Searcher>,
    stop_flag: Arc<AtomicBool>,
    shared_nodes: Arc<AtomicU64>,
    hist: Vec<i16>,      // [color][from][to]
    cap_hist: Vec<i16>,  // [piece][to][captured type]
    cont_hist: Vec<i16>, // [prev piece][prev to][piece][to]
    corr_pawn: Vec<i16>, // [side to move][pawn structure]
    pawn_hist: Vec<i16>, // [pawn structure][piece][to]
    pk: [usize; MAX_PLY + 2],        // pawn-structure slot of the node at each ply
    cutoffs: [u8; MAX_PLY + 4],      // beta cutoffs among the children searched at each ply
    reduction: [i32; MAX_PLY + 2],   // late-move reduction with which the node at each ply was entered
    root_nodes: Vec<u64>,            // [from][to]: nodes spent below each root move in this search
    corr_np: Vec<i16>,   // [side to move][color][that color's pieces]
    counter: [[Move; 64]; 12],
    killers: [[Move; 2]; MAX_PLY + 2],
    acc: Vec<Accumulator>,
    acc_cache: nnue::AccCache,
    pending: Vec<Pending>,           // by ply: how to build that ply's accumulator from the one before
    acc_ready: [bool; MAX_PLY + 2],  // by ply: the accumulator is up to date
    frames: [Frame; MAX_PLY + 2],
    /// Hashes of every position from the start of the game to the current search node.
    pub keys: Vec<u64>,
    pv: Vec<[Move; MAX_PLY + 1]>,
    pv_len: [usize; MAX_PLY + 2],
    lmr: [[i32; 64]; 64],
    pub p: Params,
    pub nodes: u64,
    start: Instant,
    limits: Limits,
    stop: bool,
    root_depth: i32,
    use_nnue: bool,
    /// Index in `keys` of the position just after the latest null move on the current line:
    /// repetitions are not looked for across a null move (0 = no null move on the line).
    null_key: usize,
    pub ext_stop: Option<Arc<AtomicBool>>,
    pub print_info: bool,
}

#[inline(always)]
fn mated_in(ply: usize) -> i32 {
    -MATE + ply as i32
}

#[inline(always)]
fn hist_update(h: &mut i16, bonus: i32) {
    let v = *h as i32;
    *h = (v + bonus - v * bonus.abs() / 16384) as i16;
}

#[inline(always)]
fn hist_bonus(depth: i32) -> i32 {
    (16 * depth * depth + 128 * depth - 100).clamp(16, 2200)
}

fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

/// Search constants that can be changed at run time (`setoption name <field> value N`), so
/// that they can be tuned by playing games. The defaults are what the engine plays with.
macro_rules! params {
    ($($name:ident = $default:expr, $min:expr, $max:expr;)*) => {
        #[derive(Clone, Copy)]
        pub struct Params { $(pub $name: i32,)* }
        impl Params {
            pub const fn defaults() -> Params { Params { $($name: $default,)* } }
            /// (name, default, min, max) of every parameter.
            pub const LIST: &'static [(&'static str, i32, i32, i32)] = &[$((stringify!($name), $default, $min, $max),)*];
            pub fn set(&mut self, name: &str, value: i32) -> bool {
                match name {
                    $(stringify!($name) => { self.$name = value.clamp($min, $max); true })*
                    _ => false,
                }
            }
        }
    };
}

params! {
    rfp_margin = 79, 30, 160;        // reverse futility: margin per depth
    razor_margin = 311, 100, 500;    // razoring: margin per depth
    nmp_a = 21, 0, 60;               // null move: static eval must reach beta - a*depth + b
    nmp_b = 148, 0, 400;
    nmp_eval_div = 185, 80, 500;     // null move: extra reduction per this much eval above beta
    fut_base = 116, 30, 300;         // futility pruning of quiet moves: base + slope * depth
    fut_slope = 88, 30, 200;
    hist_prune = 3347, 1000, 8000;   // prune quiet moves with history below -this * depth
    see_quiet = 55, 15, 150;         // SEE pruning thresholds per depth
    see_cap = 77, 30, 250;
    se_mult16 = 32, 8, 96;           // singular extension: beta margin per depth, in 1/16
    se_double = 26, 0, 80;           // margin for a double extension
    lmr_base = 75, 20, 160;          // late move reduction table: base and divisor, in 1/100
    lmr_div = 218, 150, 400;
    lmr_hist_div = 7538, 3000, 20000;
    asp_delta = 13, 6, 40;           // first aspiration window half-width
    qs_fut = 282, 60, 450;           // quiescence futility margin
    contempt = 10, 0, 100;           // how much worse than level a draw counts for our side, in centipawns
    corrhist = 0, 0, 1;              // correction history: 1 = adjust the static evaluation by what past searches found
    corr_w = 110, 0, 400;            // its weight, in 1/2048 per table entry
    probcut = 1, 0, 1;               // ProbCut: 1 = cut when a capture beats beta by a margin at reduced depth
    probcut_margin = 200, 80, 500;   // that margin
    tt_buckets = 1, 0, 1;            // hash table: 1 = four slots per position, replace the shallowest and oldest
    acc_cache = 1, 0, 1;             // network: 1 = rebuild accumulators from the refresh cache after king moves
    // Features under test (phase 10); each is off until it has passed its matches.
    conthist4 = 0, 0, 1;             // quiet-move history also looks at our own move two turns ago (4 plies back), at half weight
    rfp_blend = 0, 0, 1;             // reverse futility returns the average of the evaluation and beta instead of the evaluation
    asp_reduce = 0, 0, 1;            // after a fail-high at the root, repeat the search one ply shallower per fail-high
    pawnhist = 0, 0, 1;              // quiet-move history also remembers what worked in this pawn structure
    cap_fut = 0, 0, 1;               // skip captures that cannot bring a hopeless position back to alpha
    lmr_cutoffs = 0, 0, 1;           // reduce late moves more when the replies below have been cutting off often
    hindsight = 1, 0, 1;             // adjust depth by how the evaluation moved across a reduced move
    node_tm = 0, 0, 1;               // clock: move sooner when most of the search went into the best move
    lazy_acc = 0, 0, 1;              // network: update an accumulator only when a position actually gets evaluated
    // Phase 12: mat_scale, improving4, ttpv and hist_eval passed their self-play tests and were
    // installed on 2026-12-06 (a tie against Stockfish over 700 games); se_low and hind2 did not pass.
    mat_scale = 1, 0, 1;             // scale the evaluation down as material comes off the board
    improving4 = 1, 0, 1;            // "improving" falls back to the position four plies ago when two plies ago was a check
    se_low = 0, 0, 1;                // singular extensions from depth 6 instead of 8
    ttpv = 1, 0, 1;                  // reduce late moves less in positions that were on a principal variation before
    hist_eval = 1, 0, 1;             // bigger history bonus when the cutoff came in a position the evaluation thought was bad
    hind2 = 0, 0, 1;                 // hindsight extension already after a reduction of 2 instead of 3
    // Features under test (phase 13); each is off until it has passed its matches.
    deeper = 0, 0, 1;                // after a reduced search beats alpha, re-search one ply deeper or shallower by how far it beat it
    cut2 = 0, 0, 1;                  // one more ply of reduction at an expected cut node that has no hash move
    ttcap = 0, 0, 1;                 // reduce quiet moves one ply more when the hash move is a capture
    caphist_lmr = 0, 0, 1;           // captures: reduction adjusted by the capture history
    oppworse = 0, 0, 1;              // reverse futility: smaller margin when the opponent's last move worsened their evaluation
}

/// Correction history: for positions that share a pawn structure (or one side's piece
/// placement), how far the search result has tended to be from the static evaluation.
/// Indexed by side to move and a hash of the structure; entries are kept within +-CORR_LIMIT.
const PAWN_HIST_SIZE: usize = 512;

/// Slot of `pos`'s pawn structure in the pawn history.
#[inline(always)]
fn pawn_slot(pos: &Position) -> usize {
    let pk = (pos.pieces[PAWN] & pos.colors[0])
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((pos.pieces[PAWN] & pos.colors[1]).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
    ((pk ^ (pk >> 29)).wrapping_mul(0x1656_67B1_9E37_79F9) >> 55) as usize
}

const CORR_SIZE: usize = 16384;
const CORR_LIMIT: i32 = 1024;

/// Table slots for `pos`: pawn structure, white's pieces, black's pieces.
#[inline(always)]
fn corr_keys(pos: &Position) -> [usize; 3] {
    const M: [u64; 6] = [
        0x9E37_79B9_7F4A_7C15,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0xD6E8_FEB8_6659_FD93,
        0xFF51_AFD7_ED55_8CCD,
        0xC4CE_B9FE_1A85_EC53,
    ];
    let side = |c: usize| {
        let mut k = 0u64;
        for pt in KNIGHT..=KING {
            k = k.wrapping_add((pos.pieces[pt] & pos.colors[c]).wrapping_mul(M[pt]));
        }
        ((k ^ (k >> 29)).wrapping_mul(M[0]) >> 50) as usize
    };
    let pk = (pos.pieces[PAWN] & pos.colors[0])
        .wrapping_mul(M[0])
        .wrapping_add((pos.pieces[PAWN] & pos.colors[1]).wrapping_mul(M[1]));
    [((pk ^ (pk >> 29)).wrapping_mul(M[2]) >> 50) as usize, side(0), side(1)]
}

const PIECE_VAL: [i32; 13] = [100, 320, 330, 500, 900, 0, 100, 320, 330, 500, 900, 0, 0];

impl Searcher {
    pub fn new(tt_mb: usize) -> Searcher {
        let s = Searcher::with_tt(Arc::new(TT::new(tt_mb)));
        s.tt.set_buckets(s.p.tt_buckets != 0);
        s
    }

    fn with_tt(tt: Arc<TT>) -> Searcher {
        let mut s = Searcher {
            tt,
            helpers: Vec::new(),
            stop_flag: Arc::new(AtomicBool::new(false)),
            shared_nodes: Arc::new(AtomicU64::new(0)),
            hist: vec![0; 2 * 64 * 64],
            cap_hist: vec![0; 12 * 64 * 6],
            cont_hist: vec![0; 12 * 64 * 12 * 64],
            corr_pawn: vec![0; 2 * CORR_SIZE],
            pawn_hist: vec![0; PAWN_HIST_SIZE * 12 * 64],
            pk: [0; MAX_PLY + 2],
            cutoffs: [0; MAX_PLY + 4],
            reduction: [0; MAX_PLY + 2],
            root_nodes: vec![0; 64 * 64],
            corr_np: vec![0; 2 * 2 * CORR_SIZE],
            counter: [[Move::NONE; 64]; 12],
            killers: [[Move::NONE; 2]; MAX_PLY + 2],
            acc: vec![Accumulator::zero(); MAX_PLY + 2],
            acc_cache: nnue::AccCache::new(),
            pending: vec![Pending { pos: Position::startpos(), child: Position::startpos(), mv: Move::NONE, null: true }; MAX_PLY + 2],
            acc_ready: [false; MAX_PLY + 2],
            frames: [Frame { eval: EVAL_NONE, mv: Move::NONE, piece: NO_PIECE, excluded: Move::NONE };
                MAX_PLY + 2],
            keys: Vec::with_capacity(1024),
            pv: vec![[Move::NONE; MAX_PLY + 1]; MAX_PLY + 2],
            pv_len: [0; MAX_PLY + 2],
            lmr: [[0; 64]; 64],
            p: Params::defaults(),
            nodes: 0,
            start: Instant::now(),
            limits: Limits::infinite(),
            stop: false,
            root_depth: 0,
            use_nnue: false,
            null_key: 0,
            ext_stop: None,
            print_info: false,
        };
        s.build_lmr();
        s
    }

    fn build_lmr(&mut self) {
        let (base, div) = (self.p.lmr_base as f64 / 100.0, self.p.lmr_div as f64 / 100.0);
        for d in 1..64 {
            for m in 1..64 {
                self.lmr[d][m] = (base + (d as f64).ln() * (m as f64).ln() / div) as i32;
            }
        }
    }

    /// Changes one search constant on every thread. Returns false for an unknown name.
    pub fn set_param(&mut self, name: &str, value: i32) -> bool {
        if !self.p.set(name, value) {
            return false;
        }
        self.tt.set_buckets(self.p.tt_buckets != 0);
        self.build_lmr();
        let (p, lmr) = (self.p, self.lmr);
        for h in self.helpers.iter_mut() {
            h.p = p;
            h.lmr = lmr;
        }
        true
    }

    /// Forget everything learned so far (new game).
    pub fn clear(&mut self) {
        self.tt.clear();
        self.clear_history();
        for h in self.helpers.iter_mut() {
            h.clear_history();
        }
    }

    /// Total number of search threads (1 = no helpers).
    pub fn set_threads(&mut self, n: usize) {
        self.helpers = (1..n.clamp(1, MAX_THREADS))
            .map(|_| {
                let mut h = Searcher::with_tt(self.tt.clone());
                h.p = self.p;
                h.lmr = self.lmr;
                h.stop_flag = self.stop_flag.clone();
                h.shared_nodes = self.shared_nodes.clone();
                h
            })
            .collect();
    }

    pub fn set_hash(&mut self, mb: usize) {
        self.tt = Arc::new(TT::new(mb));
        self.tt.set_buckets(self.p.tt_buckets != 0);
        let n = self.helpers.len() + 1;
        self.set_threads(n);
    }

    fn clear_history(&mut self) {
        self.hist.iter_mut().for_each(|x| *x = 0);
        self.cap_hist.iter_mut().for_each(|x| *x = 0);
        self.cont_hist.iter_mut().for_each(|x| *x = 0);
        self.corr_pawn.iter_mut().for_each(|x| *x = 0);
        self.pawn_hist.iter_mut().for_each(|x| *x = 0);
        self.corr_np.iter_mut().for_each(|x| *x = 0);
        self.counter = [[Move::NONE; 64]; 12];
        self.killers = [[Move::NONE; 2]; MAX_PLY + 2];
    }

    #[inline(always)]
    fn check_limits(&mut self) {
        if self.nodes >= self.limits.hard_nodes {
            self.stop = true;
        } else if self.nodes & 1023 == 0 {
            // With several threads, "go nodes" counts all of them (the helpers have no limits).
            if self.shared_nodes.fetch_add(1024, Ordering::Relaxed) + 1024 >= self.limits.hard_nodes {
                self.stop = true;
            }
            if self.stop_flag.load(Ordering::Relaxed) {
                self.stop = true;
            }
            if self.limits.hard_ms != u64::MAX
                && self.start.elapsed().as_millis() as u64 >= self.limits.hard_ms
            {
                self.stop = true;
            }
            if let Some(s) = &self.ext_stop {
                if s.load(Ordering::Relaxed) {
                    self.stop = true;
                }
            }
        }
    }

    /// Brings the accumulator at `ply` up to date by replaying the moves that were put off.
    #[inline(always)]
    fn materialise(&mut self, ply: usize) {
        if self.acc_ready[ply] {
            return;
        }
        let mut k = ply;
        while !self.acc_ready[k] {
            k -= 1;
        }
        for j in k + 1..=ply {
            let (a, b) = self.acc.split_at_mut(j);
            let p = &self.pending[j];
            if p.null {
                b[0] = a[j - 1];
            } else {
                let cache = if self.p.acc_cache != 0 { Some(&mut self.acc_cache) } else { None };
                nnue::update(&a[j - 1], &mut b[0], &p.pos, &p.child, p.mv, cache);
            }
            self.acc_ready[j] = true;
        }
    }

    #[inline(always)]
    fn evaluate(&mut self, pos: &Position, ply: usize) -> i32 {
        if self.use_nnue && self.p.lazy_acc != 0 {
            self.materialise(ply);
        }
        let v = if self.use_nnue { nnue::evaluate(&self.acc[ply], pos) } else { nnue::hce(pos) };
        // With less material on the board an advantage is harder to convert: scale it down
        // (full board about x1.10, bare kings x0.83).
        let v = if self.p.mat_scale != 0 {
            let m = pos.pieces[PAWN].count_ones() as i32
                + 3 * (pos.pieces[KNIGHT] | pos.pieces[BISHOP]).count_ones() as i32
                + 5 * pos.pieces[ROOK].count_ones() as i32
                + 9 * pos.pieces[QUEEN].count_ones() as i32;
            v * (240 + m) / 290
        } else {
            v
        };
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Drift towards zero as the fifty-move counter grows. Applied when an evaluation is used,
    /// not before it is stored, because the hash table key does not include the counter.
    #[inline(always)]
    fn fifty(pos: &Position, v: i32) -> i32 {
        v * (200 - pos.halfmove.min(100) as i32) / 200
    }

    /// The static evaluation `raw`, adjusted by the correction history.
    #[inline(always)]
    fn corrected(&self, pos: &Position, raw: i32) -> i32 {
        let raw = Self::fifty(pos, raw);
        if self.p.corrhist == 0 {
            return raw;
        }
        let k = corr_keys(pos);
        let s = pos.stm as usize;
        let sum = self.corr_pawn[s * CORR_SIZE + k[0]] as i32
            + self.corr_np[(s * 2) * CORR_SIZE + k[1]] as i32
            + self.corr_np[(s * 2 + 1) * CORR_SIZE + k[2]] as i32;
        (raw + sum * self.p.corr_w / 2048).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Records that the search of `pos` at `depth` came out `diff` above its static evaluation.
    fn update_correction(&mut self, pos: &Position, depth: i32, diff: i32) {
        let bonus = (diff * depth / 8).clamp(-CORR_LIMIT / 4, CORR_LIMIT / 4);
        let k = corr_keys(pos);
        let s = pos.stm as usize;
        let upd = |e: &mut i16| {
            let v = *e as i32;
            *e = (v + bonus - v * bonus.abs() / CORR_LIMIT) as i16;
        };
        upd(&mut self.corr_pawn[s * CORR_SIZE + k[0]]);
        upd(&mut self.corr_np[(s * 2) * CORR_SIZE + k[1]]);
        upd(&mut self.corr_np[(s * 2 + 1) * CORR_SIZE + k[2]]);
    }

    /// Score of a drawn position for the side to move at `ply`. With `contempt` above zero,
    /// the side Kiwibirdie is playing (the side to move at the root) counts a draw as slightly worse
    /// than level, so in equal positions it keeps playing instead of repeating moves.
    #[inline(always)]
    fn draw_score(&self, ply: usize) -> i32 {
        let c = self.p.contempt * NORMALIZE_PAWN / 100;
        if ply % 2 == 0 { -c } else { c }
    }

    /// The fifty-move rule, unless the move that reached the limit gave checkmate.
    #[inline(always)]
    fn fifty_draw(pos: &Position) -> bool {
        pos.halfmove >= 100 && !(pos.in_check() && pos.legal_moves().is_empty())
    }

    #[inline(always)]
    fn is_repetition(&self, pos: &Position) -> bool {
        let n = self.keys.len();
        let lim = (pos.halfmove as usize).min(n - 1).min(n - 1 - self.null_key);
        let mut i = 2;
        while i <= lim {
            if self.keys[n - 1 - i] == pos.hash {
                return true;
            }
            i += 2;
        }
        false
    }

    #[inline(always)]
    fn cont_idx(&self, ply: usize, back: usize, pc: u8, to: usize) -> Option<usize> {
        if ply < back {
            return None;
        }
        let f = &self.frames[ply - back];
        if f.piece == NO_PIECE {
            return None;
        }
        Some(((f.piece as usize * 64 + f.mv.to()) * 12 + pc as usize) * 64 + to)
    }

    #[inline(always)]
    fn quiet_history(&self, pos: &Position, ply: usize, m: Move) -> i32 {
        let pc = pos.board[m.from()];
        let mut h = self.hist[(pos.stm as usize * 64 + m.from()) * 64 + m.to()] as i32;
        if let Some(i) = self.cont_idx(ply, 1, pc, m.to()) {
            h += self.cont_hist[i] as i32;
        }
        if let Some(i) = self.cont_idx(ply, 2, pc, m.to()) {
            h += self.cont_hist[i] as i32;
        }
        if self.p.conthist4 != 0 {
            if let Some(i) = self.cont_idx(ply, 4, pc, m.to()) {
                h += self.cont_hist[i] as i32 / 2;
            }
        }
        if self.p.pawnhist != 0 {
            h += self.pawn_hist[(self.pk[ply] * 12 + pc as usize) * 64 + m.to()] as i32;
        }
        h
    }

    fn update_quiet(&mut self, pos: &Position, ply: usize, m: Move, bonus: i32) {
        let pc = pos.board[m.from()];
        hist_update(&mut self.hist[(pos.stm as usize * 64 + m.from()) * 64 + m.to()], bonus);
        for back in [1, 2] {
            if let Some(i) = self.cont_idx(ply, back, pc, m.to()) {
                hist_update(&mut self.cont_hist[i], bonus);
            }
        }
        if self.p.conthist4 != 0 {
            if let Some(i) = self.cont_idx(ply, 4, pc, m.to()) {
                hist_update(&mut self.cont_hist[i], bonus);
            }
        }
        if self.p.pawnhist != 0 {
            hist_update(&mut self.pawn_hist[(self.pk[ply] * 12 + pc as usize) * 64 + m.to()], bonus);
        }
    }

    #[inline(always)]
    fn cap_idx(pos: &Position, m: Move) -> usize {
        let pc = pos.board[m.from()] as usize;
        let cap = if m.is_ep() || !m.is_capture() { PAWN } else { (pos.board[m.to()] % 6) as usize };
        (pc * 64 + m.to()) * 6 + cap
    }

    fn score_moves(
        &self,
        pos: &Position,
        ply: usize,
        list: &MoveList,
        scores: &mut [i32; 256],
        tt_move: Move,
    ) {
        let k1 = self.killers[ply][0];
        let k2 = self.killers[ply][1];
        let cm = if ply >= 1 && self.frames[ply - 1].piece != NO_PIECE {
            let f = &self.frames[ply - 1];
            self.counter[f.piece as usize][f.mv.to()]
        } else {
            Move::NONE
        };
        for i in 0..list.len {
            let m = list.moves[i];
            scores[i] = if m == tt_move {
                2_000_000_000
            } else if !m.is_quiet() {
                let victim = if m.is_ep() { 100 } else { PIECE_VAL[pos.board[m.to()] as usize] };
                let promo = if m.is_promo() { PIECE_VAL[m.promo_pt()] } else { 0 };
                let s = (victim + promo) * 32 + self.cap_hist[Self::cap_idx(pos, m)] as i32;
                let good = if m.is_promo() { m.promo_pt() == QUEEN } else { pos.see_ge(m, -20) };
                if good {
                    1_000_000_000 + s
                } else {
                    -1_000_000_000 + s
                }
            } else if m == k1 {
                900_000_000
            } else if m == k2 {
                800_000_000
            } else if m == cm {
                700_000_000
            } else {
                self.quiet_history(pos, ply, m)
            };
        }
    }

    #[inline(always)]
    fn pick(list: &mut MoveList, scores: &mut [i32; 256], i: usize) -> (Move, i32) {
        let mut best = i;
        for j in i + 1..list.len {
            if scores[j] > scores[best] {
                best = j;
            }
        }
        list.moves.swap(i, best);
        scores.swap(i, best);
        (list.moves[i], scores[i])
    }

    #[inline(always)]
    fn push_move(&mut self, pos: &Position, child: &Position, m: Move, ply: usize) {
        self.tt.prefetch(child.hash);
        self.frames[ply].mv = m;
        self.frames[ply].piece = pos.board[m.from()];
        if self.use_nnue {
            if self.p.lazy_acc != 0 {
                self.pending[ply + 1] = Pending { pos: *pos, child: *child, mv: m, null: false };
                self.acc_ready[ply + 1] = false;
            } else {
                let (a, b) = self.acc.split_at_mut(ply + 1);
                let cache = if self.p.acc_cache != 0 { Some(&mut self.acc_cache) } else { None };
                nnue::update(&a[ply], &mut b[0], pos, child, m, cache);
            }
        }
        self.keys.push(child.hash);
    }

    fn qsearch(&mut self, pos: &Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        self.check_limits();
        if self.stop {
            return 0;
        }
        if pos.insufficient_material() || self.is_repetition(pos) || Self::fifty_draw(pos) {
            return self.draw_score(ply);
        }
        if ply >= MAX_PLY - 1 {
            let v = self.evaluate(pos, ply);
            return Self::fifty(pos, v);
        }
        let in_check = pos.in_check();
        let tte = self.tt.probe(pos.hash);
        let mut tt_move = Move::NONE;
        if let Some(e) = tte {
            let s = score_from_tt(e.score as i32, ply);
            if e.bound == B_EXACT
                || (e.bound == B_LOWER && s >= beta)
                || (e.bound == B_UPPER && s <= alpha)
            {
                return s;
            }
            tt_move = Move(e.mv);
        }
        let raw_eval;
        let mut best;
        if in_check {
            raw_eval = EVAL_NONE;
            best = -INF;
        } else {
            raw_eval = match tte {
                Some(e) if e.eval as i32 != EVAL_NONE && (e.eval as i32).abs() < 32000 => e.eval as i32,
                _ => self.evaluate(pos, ply),
            };
            best = self.corrected(pos, raw_eval);
            if let Some(e) = tte {
                let s = score_from_tt(e.score as i32, ply);
                if (e.bound == B_LOWER && s > best) || (e.bound == B_UPPER && s < best) {
                    best = s;
                }
            }
            if best >= beta {
                return best;
            }
            if best > alpha {
                alpha = best;
            }
        }
        let stand = best;

        let mut list = MoveList::new();
        let mut scores = [0i32; 256];
        pos.gen(&mut list, !in_check);
        if self.p.pawnhist != 0 {
            self.pk[ply] = pawn_slot(pos);
        }
        self.score_moves(pos, ply, &list, &mut scores, tt_move);
        let mut best_move = Move::NONE;
        let mut legal = 0;
        for i in 0..list.len {
            let (m, sc) = Self::pick(&mut list, &mut scores, i);
            if !in_check {
                if sc < 0 {
                    break; // only losing captures remain
                }
                // Futility: even winning the piece cleanly does not reach alpha.
                if !m.is_promo() {
                    let victim = if m.is_ep() { 100 } else { PIECE_VAL[pos.board[m.to()] as usize] };
                    let gain = stand + self.p.qs_fut + victim;
                    if gain <= alpha {
                        if gain > best {
                            best = gain;
                        }
                        continue;
                    }
                }
            } else if legal > 0 && best > -MATE_BOUND && m.is_quiet() {
                continue; // already have an escape; quiet evasions are not worth the nodes here
            }
            let mut child = *pos;
            if !child.make(m) {
                continue;
            }
            legal += 1;
            self.push_move(pos, &child, m, ply);
            let score = -self.qsearch(&child, -beta, -alpha, ply + 1);
            self.keys.pop();
            if self.stop {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    alpha = score;
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        if in_check && legal == 0 {
            return mated_in(ply);
        }
        let bound = if best >= beta { B_LOWER } else { B_UPPER };
        self.tt.store(pos.hash, best_move, score_to_tt(best, ply), raw_eval, 0, bound, tte.map_or(false, |e| e.pv));
        best
    }

    fn search(
        &mut self,
        pos: &Position,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        cutnode: bool,
    ) -> i32 {
        let pv_node = beta - alpha > 1;
        let root = ply == 0;
        self.pv_len[ply] = 0;
        let in_check = pos.in_check();
        if depth <= 0 {
            if !in_check {
                return self.qsearch(pos, alpha, beta, ply);
            }
            depth = 1;
        }
        self.nodes += 1;
        self.check_limits();
        if self.stop {
            return 0;
        }
        if !root {
            if pos.insufficient_material() || self.is_repetition(pos) || Self::fifty_draw(pos) {
                return self.draw_score(ply);
            }
            if ply >= MAX_PLY - 1 {
                return if in_check {
                    0
                } else {
                    let v = self.evaluate(pos, ply);
                    Self::fifty(pos, v)
                };
            }
            alpha = alpha.max(mated_in(ply));
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        let us = pos.stm as usize;
        let excluded = self.frames[ply].excluded;
        let singular_search = !excluded.is_none();

        // Transposition table
        let tte = if singular_search { None } else { self.tt.probe(pos.hash) };
        let tt_pv = pv_node || tte.map_or(false, |e| e.pv);
        let mut tt_move = Move::NONE;
        let mut tt_score = 0;
        let mut tt_depth = -1;
        let mut tt_bound = B_NONE;
        if let Some(e) = tte {
            tt_move = Move(e.mv);
            tt_score = score_from_tt(e.score as i32, ply);
            tt_depth = e.depth as i32;
            tt_bound = e.bound;
            if !pv_node
                && tt_depth >= depth
                && (tt_bound == B_EXACT
                    || (tt_bound == B_LOWER && tt_score >= beta)
                    || (tt_bound == B_UPPER && tt_score <= alpha))
            {
                return tt_score;
            }
        }

        // Static evaluation
        // `raw_eval` is the network's answer (the value kept in the hash table); `static_eval`
        // is that adjusted by the correction history; `eval` may also be refined by a hash score.
        let raw_eval;
        let static_eval;
        let mut eval;
        if in_check {
            raw_eval = EVAL_NONE;
            static_eval = EVAL_NONE;
            eval = EVAL_NONE;
        } else {
            raw_eval = match tte {
                Some(e) if (e.eval as i32).abs() < 32000 => e.eval as i32,
                _ => self.evaluate(pos, ply),
            };
            static_eval = self.corrected(pos, raw_eval);
            eval = static_eval;
            if tt_bound != B_NONE
                && ((tt_bound == B_LOWER && tt_score > eval)
                    || (tt_bound == B_UPPER && tt_score < eval)
                    || tt_bound == B_EXACT)
            {
                eval = tt_score;
            }
        }
        self.frames[ply].eval = static_eval;
        let improving = !in_check
            && ply >= 2
            && if self.frames[ply - 2].eval != EVAL_NONE {
                static_eval > self.frames[ply - 2].eval
            } else {
                self.p.improving4 != 0
                    && ply >= 4
                    && self.frames[ply - 4].eval != EVAL_NONE
                    && static_eval > self.frames[ply - 4].eval
            };
        self.killers[ply + 1] = [Move::NONE; 2];
        self.cutoffs[ply + 2] = 0;
        if self.p.pawnhist != 0 {
            self.pk[ply] = pawn_slot(pos);
        }
        // Hindsight: the move into this node was reduced. If the evaluation did not move in
        // the opponent's favour, the reduction was too harsh; if both sides' evaluations add up
        // to a clear plus, it was not harsh enough.
        if self.p.hindsight != 0 && !root && !in_check && !singular_search && self.frames[ply - 1].eval != EVAL_NONE {
            let prior = self.reduction[ply];
            let sum = static_eval + self.frames[ply - 1].eval;
            if prior >= if self.p.hind2 != 0 { 2 } else { 3 } && sum <= 0 {
                depth += 1;
            } else if prior >= 2 && depth >= 2 && sum > 170 {
                depth -= 1;
            }
        }

        if !pv_node && !in_check && !singular_search {
            // Reverse futility pruning
            let opp_worse = self.p.oppworse != 0
                && ply >= 1
                && self.frames[ply - 1].eval != EVAL_NONE
                && static_eval + self.frames[ply - 1].eval > 1;
            if depth <= 8
                && eval - self.p.rfp_margin * (depth - improving as i32) + (opp_worse as i32) * self.p.rfp_margin / 3 >= beta
                && eval < MATE_BOUND
            {
                return if self.p.rfp_blend != 0 && beta > -MATE_BOUND { (eval + beta) / 2 } else { eval };
            }
            // Razoring
            if depth <= 3 && eval + self.p.razor_margin * depth < alpha {
                let s = self.qsearch(pos, alpha, beta, ply);
                if self.stop {
                    return 0;
                }
                if s < alpha {
                    return s;
                }
            }
            // Null move pruning
            if depth >= 3
                && eval >= beta
                && static_eval >= beta - self.p.nmp_a * depth + self.p.nmp_b
                && ply >= 1
                && self.frames[ply - 1].piece != NO_PIECE
                && pos.has_non_pawn(us)
                && beta > -MATE_BOUND
            {
                let r = 4 + depth / 4 + ((eval - beta) / self.p.nmp_eval_div).min(3);
                let mut child = *pos;
                child.make_null();
                self.frames[ply].mv = Move::NONE;
                self.frames[ply].piece = NO_PIECE;
                if self.use_nnue {
                    if self.p.lazy_acc != 0 {
                        self.pending[ply + 1].null = true;
                        self.acc_ready[ply + 1] = false;
                    } else {
                        let (a, b) = self.acc.split_at_mut(ply + 1);
                        b[0] = a[ply];
                    }
                }
                self.keys.push(child.hash);
                let saved_null = self.null_key;
                self.null_key = self.keys.len() - 1;
                let s = -self.search(&child, -beta, -beta + 1, depth - r, ply + 1, !cutnode);
                self.null_key = saved_null;
                self.keys.pop();
                if self.stop {
                    return 0;
                }
                if s >= beta {
                    return if s >= MATE_BOUND { beta } else { s };
                }
            }
        }

        // ProbCut: if a good capture already scores well above beta in a shallower search,
        // a full-depth search would almost certainly fail high too.
        let pc_beta = beta + self.p.probcut_margin - 60 * improving as i32;
        if self.p.probcut != 0
            && !pv_node
            && !in_check
            && !singular_search
            && depth >= 5
            && beta.abs() < MATE_BOUND
            && !(tt_depth >= depth - 3 && tt_score < pc_beta)
        {
            let mut list = MoveList::new();
            let mut scores = [0i32; 256];
            pos.gen(&mut list, true);
            self.score_moves(pos, ply, &list, &mut scores, tt_move);
            for i in 0..list.len {
                let (m, _) = Self::pick(&mut list, &mut scores, i);
                if m.is_quiet() || !pos.see_ge(m, pc_beta - static_eval) {
                    continue;
                }
                let mut child = *pos;
                if !child.make(m) {
                    continue;
                }
                self.push_move(pos, &child, m, ply);
                let mut s = -self.qsearch(&child, -pc_beta, -pc_beta + 1, ply + 1);
                if s >= pc_beta && !self.stop {
                    s = -self.search(&child, -pc_beta, -pc_beta + 1, depth - 4, ply + 1, !cutnode);
                }
                self.keys.pop();
                if self.stop {
                    return 0;
                }
                if s >= pc_beta {
                    self.tt.store(pos.hash, m, score_to_tt(s, ply), raw_eval, depth - 3, B_LOWER, tt_pv);
                    return if s.abs() < MATE_BOUND { s - (pc_beta - beta) } else { s };
                }
            }
        }

        // Internal iterative reduction
        if depth >= 4 && tt_move.is_none() && !singular_search && (pv_node || cutnode) {
            depth -= 1;
        }

        let mut list = MoveList::new();
        let mut scores = [0i32; 256];
        pos.gen(&mut list, false);
        self.score_moves(pos, ply, &list, &mut scores, tt_move);

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = Move::NONE;
        let mut moves_seen = 0usize;
        let mut skip_quiets = false;
        let mut fut_pruned = false; // quiet moves were skipped as hopeless without being searched
        let mut quiets_tried = [Move::NONE; 64];
        let mut n_quiets = 0;
        let mut caps_tried = [Move::NONE; 32];
        let mut n_caps = 0;
        let lmp_limit = ((3 + depth * depth) / (2 - improving as i32)) as usize;

        for i in 0..list.len {
            let (m, sc) = Self::pick(&mut list, &mut scores, i);
            if m == excluded {
                continue;
            }
            let quiet = m.is_quiet();
            let hist_score = if quiet { self.quiet_history(pos, ply, m) } else { 0 };

            // Shallow-depth pruning
            if !root && best > -MATE_BOUND && pos.has_non_pawn(us) {
                let lmr_d = (depth - self.lmr[depth.min(63) as usize][moves_seen.min(63)]).max(0);
                if quiet {
                    if skip_quiets {
                        continue;
                    }
                    if depth <= 8 && moves_seen >= lmp_limit {
                        skip_quiets = true;
                        continue;
                    }
                    if !in_check && lmr_d <= 8 && static_eval + self.p.fut_base + self.p.fut_slope * lmr_d <= alpha {
                        skip_quiets = true;
                        fut_pruned = true;
                        continue;
                    }
                    if lmr_d <= 3 && hist_score < -self.p.hist_prune * depth {
                        continue;
                    }
                    if depth <= 8 && !pos.see_ge(m, -self.p.see_quiet * lmr_d) {
                        continue;
                    }
                } else {
                    if self.p.cap_fut != 0
                        && !in_check
                        && lmr_d <= 6
                        && !m.is_promo()
                        && static_eval + 230 + 220 * lmr_d + (if m.is_ep() { 100 } else { PIECE_VAL[pos.board[m.to()] as usize] }) <= alpha
                    {
                        continue;
                    }
                    if depth <= 7 && sc < 0 && !pos.see_ge(m, -self.p.see_cap * depth) {
                        continue;
                    }
                }
            }

            // Singular extension: is the hash move much better than every alternative?
            let mut ext = 0;
            if !root
                && depth >= if self.p.se_low != 0 { 6 } else { 8 }
                && m == tt_move
                && !singular_search
                && tt_depth >= depth - 3
                && tt_bound != B_UPPER
                && tt_score.abs() < MATE_BOUND
                && (ply as i32) < 2 * self.root_depth
            {
                let sbeta = tt_score - self.p.se_mult16 * depth / 16;
                self.frames[ply].excluded = m;
                let s = self.search(pos, sbeta - 1, sbeta, (depth - 1) / 2, ply, cutnode);
                self.frames[ply].excluded = Move::NONE;
                if self.stop {
                    return 0;
                }
                if s < sbeta {
                    ext = if !pv_node && s < sbeta - self.p.se_double { 2 } else { 1 };
                } else if sbeta >= beta {
                    return sbeta; // multi-cut
                } else if tt_score >= beta || cutnode {
                    ext = -1;
                }
                self.frames[ply].eval = static_eval;
                self.pv_len[ply] = 0;
            }

            let mut child = *pos;
            if !child.make(m) {
                continue;
            }
            moves_seen += 1;
            let nodes_before = self.nodes;
            self.push_move(pos, &child, m, ply);
            let gives_check = child.in_check();
            let new_depth = depth - 1 + ext;
            let mut score;

            if depth >= 2 && moves_seen > 1 + (pv_node as usize) + (root as usize) {
                let mut r = self.lmr[depth.min(63) as usize][moves_seen.min(63)];
                if quiet {
                    r += !improving as i32;
                    r -= (hist_score / self.p.lmr_hist_div).clamp(-2, 2);
                    if sc >= 700_000_000 {
                        r -= 1; // killer or counter move
                    }
                    if self.p.ttcap != 0 && tt_move.is_capture() {
                        r += 1;
                    }
                } else {
                    r = if sc > 0 { r / 2 } else { r * 3 / 4 };
                    if self.p.caphist_lmr != 0 && m.is_capture() {
                        r -= (self.cap_hist[Self::cap_idx(pos, m)] as i32 / 5000).clamp(-2, 2);
                    }
                }
                r += cutnode as i32;
                if self.p.cut2 != 0 && cutnode && tt_move == Move::NONE {
                    r += 1;
                }
                r -= pv_node as i32;
                if self.p.ttpv != 0 && tt_pv && !pv_node {
                    r -= 1;
                }
                r -= gives_check as i32;
                r -= in_check as i32;
                if self.p.lmr_cutoffs != 0 && self.cutoffs[ply + 1] > 2 {
                    r += 1;
                }
                let d = (new_depth - r).clamp(1, new_depth.max(1));
                self.reduction[ply + 1] = new_depth - d;
                score = -self.search(&child, -alpha - 1, -alpha, d, ply + 1, true);
                self.reduction[ply + 1] = 0;
                if score > alpha && d < new_depth {
                    let mut nd = new_depth;
                    if self.p.deeper != 0 {
                        nd += (score > best + 40 + 2 * new_depth) as i32;
                        nd -= (score < best + new_depth) as i32;
                    }
                    if nd > d {
                        score = -self.search(&child, -alpha - 1, -alpha, nd, ply + 1, !cutnode);
                    }
                }
            } else if !pv_node || moves_seen > 1 {
                self.reduction[ply + 1] = 0;
                score = -self.search(&child, -alpha - 1, -alpha, new_depth, ply + 1, !cutnode);
            } else {
                score = alpha + 1; // force the full-window search below
            }
            if pv_node && (moves_seen == 1 || score > alpha) {
                self.reduction[ply + 1] = 0;
                score = -self.search(&child, -beta, -alpha, new_depth, ply + 1, false);
            }
            if root {
                self.root_nodes[m.from() * 64 + m.to()] += self.nodes - nodes_before;
            }
            self.keys.pop();
            if self.stop {
                return 0;
            }

            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    alpha = score;
                    if pv_node {
                        let n = self.pv_len[ply + 1];
                        let (a, b) = self.pv.split_at_mut(ply + 1);
                        a[ply][0] = m;
                        a[ply][1..=n].copy_from_slice(&b[0][..n]);
                        self.pv_len[ply] = n + 1;
                    }
                    if score >= beta {
                        break;
                    }
                }
            }
            if quiet {
                if n_quiets < 64 {
                    quiets_tried[n_quiets] = m;
                    n_quiets += 1;
                }
            } else if n_caps < 32 {
                caps_tried[n_caps] = m;
                n_caps += 1;
            }
        }

        if moves_seen == 0 {
            return if singular_search {
                alpha
            } else if in_check {
                mated_in(ply)
            } else {
                self.draw_score(ply)
            };
        }

        if best >= beta {
            self.cutoffs[ply] = self.cutoffs[ply].saturating_add(1);
            let bonus = hist_bonus(depth + (self.p.hist_eval != 0 && !in_check && static_eval <= orig_alpha) as i32);
            if best_move.is_quiet() {
                if self.killers[ply][0] != best_move {
                    self.killers[ply][1] = self.killers[ply][0];
                    self.killers[ply][0] = best_move;
                }
                if ply >= 1 && self.frames[ply - 1].piece != NO_PIECE {
                    let f = self.frames[ply - 1];
                    self.counter[f.piece as usize][f.mv.to()] = best_move;
                }
                self.update_quiet(pos, ply, best_move, bonus);
                for &q in &quiets_tried[..n_quiets] {
                    self.update_quiet(pos, ply, q, -bonus);
                }
            } else {
                hist_update(&mut self.cap_hist[Self::cap_idx(pos, best_move)], bonus);
            }
            for &c in &caps_tried[..n_caps] {
                hist_update(&mut self.cap_hist[Self::cap_idx(pos, c)], -bonus);
            }
        }

        if !singular_search {
            let bound = if best >= beta {
                B_LOWER
            } else if alpha > orig_alpha {
                B_EXACT
            } else {
                B_UPPER
            };
            self.tt.store(pos.hash, best_move, score_to_tt(best, ply), raw_eval, depth, bound, tt_pv);
            // Correction history: learn from this result unless it was decided by a capture,
            // is only a bound on the wrong side of the static evaluation, or is a fail-low in
            // which the quiet moves were never searched (then `best` says little about them).
            if self.p.corrhist != 0
                && !in_check
                && (best_move.is_none() || best_move.is_quiet())
                && best.abs() < MATE_BOUND
                && !(bound == B_LOWER && best <= static_eval)
                && !(bound == B_UPPER && best >= static_eval)
                && !(best_move.is_none() && fut_pruned)
            {
                self.update_correction(pos, depth, best - static_eval);
            }
        }
        best
    }

    /// Runs an iterative-deepening search. `history` holds the hashes of all earlier game
    /// positions (not including `pos` itself) for repetition detection.
    pub fn go(&mut self, pos: &Position, history: &[u64], limits: Limits) -> SearchResult {
        self.stop_flag.store(false, Ordering::Relaxed);
        self.shared_nodes.store(0, Ordering::Relaxed);
        self.tt.new_search();
        if self.helpers.is_empty() {
            return self.go_inner(pos, history, limits, None);
        }
        // Lazy SMP: helper threads search the same position with no limits of their own and
        // feed the shared hash table; the main thread owns the clock and the final answer.
        let mut helpers = std::mem::take(&mut self.helpers);
        let flag = self.stop_flag.clone();
        let result = std::thread::scope(|s| {
            for (i, h) in helpers.iter_mut().enumerate() {
                std::thread::Builder::new()
                    .stack_size(16 << 20)
                    .spawn_scoped(s, move || {
                        h.go_inner(pos, history, Limits::infinite(), Some(i));
                    })
                    .expect("cannot start search thread");
            }
            let r = self.go_inner(pos, history, limits, None);
            flag.store(true, Ordering::Relaxed);
            r
        });
        self.helpers = helpers;
        result
    }

    fn go_inner(&mut self, pos: &Position, history: &[u64], limits: Limits, helper: Option<usize>) -> SearchResult {
        self.nodes = 0;
        self.stop = false;
        self.start = Instant::now();
        self.limits = limits;
        self.use_nnue = nnue::enabled();
        self.keys.clear();
        self.keys.extend_from_slice(history);
        self.keys.push(pos.hash);
        self.null_key = 0;
        self.killers = [[Move::NONE; 2]; MAX_PLY + 2];
        self.root_nodes.iter_mut().for_each(|x| *x = 0);
        self.reduction = [0; MAX_PLY + 2];
        self.cutoffs = [0; MAX_PLY + 4];
        for f in self.frames.iter_mut() {
            *f = Frame { eval: EVAL_NONE, mv: Move::NONE, piece: NO_PIECE, excluded: Move::NONE };
        }
        if self.use_nnue {
            if self.p.acc_cache != 0 {
                nnue::refresh_cached(&mut self.acc[0], pos, &mut self.acc_cache);
            } else {
                nnue::refresh(&mut self.acc[0], pos);
            }
            self.acc_ready = [false; MAX_PLY + 2];
            self.acc_ready[0] = true;
        }

        let legal = pos.legal_moves();
        let mut result = SearchResult { best: Move::NONE, score: 0, depth: 0, pv: Vec::new() };
        if legal.is_empty() {
            return result;
        }
        result.best = legal[0];
        result.pv = vec![legal[0]];

        // Every other helper starts one ply deeper so the threads do not all do identical work.
        let first_depth = if matches!(helper, Some(i) if i % 2 == 0) { 2 } else { 1 };
        // For the smarter clock: how many depths in a row the best move has held, and the last score.
        let smart = helper.is_none() && limits.soft_ms != u64::MAX && limits.soft_ms < limits.hard_ms && TM_SMART.load(Ordering::Relaxed) != 0;
        let (mut steady, mut last_best, mut last_score) = (0usize, Move::NONE, 0i32);
        for depth in first_depth..=limits.depth.min(MAX_PLY as i32 - 1) {
            self.root_depth = depth;
            let mut delta = self.p.asp_delta;
            let (mut alpha, mut beta) = if depth >= 5 {
                (result.score - delta, result.score + delta)
            } else {
                (-INF, INF)
            };
            let mut score;
            let mut fail_highs = 0;
            loop {
                let d = if self.p.asp_reduce != 0 { (depth - fail_highs).max(1) } else { depth };
                score = self.search(pos, alpha, beta, d, 0, false);
                if self.stop {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (score - delta).max(-INF);
                    fail_highs = 0;
                } else if score >= beta {
                    fail_highs += 1;
                    beta = (score + delta).min(INF);
                    // A fail-high at the root still tells us the best move.
                    if self.pv_len[0] > 0 {
                        result.best = self.pv[0][0];
                        result.pv = self.pv[0][..self.pv_len[0]].to_vec();
                    }
                } else {
                    break;
                }
                delta += delta / 2 + 4;
                if delta > 1500 {
                    alpha = -INF;
                    beta = INF;
                }
            }
            if self.stop {
                break;
            }
            if self.pv_len[0] > 0 {
                result.best = self.pv[0][0];
                result.pv = self.pv[0][..self.pv_len[0]].to_vec();
            }
            result.score = score;
            result.depth = depth;
            let ms = self.start.elapsed().as_millis() as u64;
            if self.print_info {
                let sc = if score.abs() >= MATE_BOUND {
                    let plies = MATE - score.abs();
                    format!("mate {}", if score > 0 { (plies + 1) / 2 } else { -(plies + 1) / 2 })
                } else {
                    format!("cp {}", display_cp(score))
                };
                let pv: Vec<String> = result.pv.iter().map(|m| m.to_uci()).collect();
                let nodes = self.nodes.max(self.shared_nodes.load(Ordering::Relaxed));
                println!(
                    "info depth {} score {} nodes {} nps {} time {} pv {}",
                    depth,
                    sc,
                    nodes,
                    nodes * 1000 / ms.max(1),
                    ms,
                    pv.join(" ")
                );
            }
            let mut soft_ms = limits.soft_ms;
            if smart {
                steady = if result.best == last_best { steady + 1 } else { 0 };
                // Share of the usual thinking time, in percent, by how settled the best move is.
                let by_move = [200u64, 160, 135, 115, 100, 90, 82][steady.min(6)];
                // A score that has just dropped means trouble: look for something better.
                let drop = display_cp(last_score) - display_cp(score);
                let by_score = if depth < 8 { 100 } else if drop >= 60 { 145 } else if drop >= 25 { 120 } else { 100 };
                // Share of this search's nodes that went into the best move: a move that took
                // nearly all the effort is settled, one that took little is still in doubt.
                let by_nodes = if self.p.node_tm != 0 && depth >= 8 && self.nodes > 0 {
                    let frac = self.root_nodes[result.best.from() * 64 + result.best.to()] * 100 / self.nodes;
                    (155 - frac.min(100)).clamp(60, 140)
                } else {
                    100
                };
                soft_ms = (limits.soft_ms * by_move / 100 * by_score / 100 * by_nodes / 100).min(limits.hard_ms);
                last_best = result.best;
                last_score = score;
            }
            if self.nodes.max(self.shared_nodes.load(Ordering::Relaxed)) >= limits.soft_nodes || (limits.soft_ms != u64::MAX && ms >= soft_ms) {
                break;
            }
            // Forced move or a mate already found: no point thinking longer on the clock.
            if limits.soft_ms != u64::MAX && (legal.len() == 1 || (score.abs() >= MATE_BOUND && depth >= 12 && depth >= 2 * (MATE - score.abs()))) {
                break;
            }
        }
        result
    }
}
