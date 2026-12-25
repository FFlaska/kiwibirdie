//! NNUE evaluation, multi-layer ("deep") network in the layout of bullet's multi-layer example:
//!   (768 x king buckets -> HIDDEN) x 2 perspectives, clipped ReLU, the two halves of each
//!   perspective multiplied pairwise -> L2 -> L3 -> 1, squared clipped ReLU, with the last
//!   three layers in 8 output buckets by piece count.
//! The first layer is updated incrementally as moves are made (the "efficiently updatable" part).
//! With king buckets the first layer depends on where the own king stands (and the board is
//! mirrored so that the king is always on files a-d); crossing a bucket boundary recomputes
//! that side's half from scratch.
//! The network file is the `quantised.bin` that bullet writes (trainer/kiwi-bullet/src/bin/deep.rs).
#![allow(static_mut_refs)]

use crate::board::*;

const fn env_usize(v: Option<&str>, default: usize) -> usize {
    match v {
        None => default,
        Some(s) => {
            let b = s.as_bytes();
            let (mut i, mut n) = (0, 0);
            while i < b.len() {
                n = n * 10 + (b[i] - b'0') as usize;
                i += 1;
            }
            n
        }
    }
}

/// Network shape, fixed at compile time (KIWI_HIDDEN / KIWI_KB environment variables).
pub const HIDDEN: usize = env_usize(option_env!("KIWI_HIDDEN"), 2048);
pub const KB: usize = env_usize(option_env!("KIWI_KB"), 10);
const _: () = assert!(HIDDEN % 16 == 0 && (KB == 1 || KB == 4 || KB == 10));
pub const INPUTS: usize = 768 * KB;
pub const BUCKETS: usize = 8;
pub const L2: usize = 16;
pub const L3: usize = 32;
const HALF: usize = HIDDEN / 2;
const _: () = assert!(HIDDEN % 64 == 0);
const QA: i32 = 255;
const QB: i32 = 64;
/// Centipawns per unit of network output. The networks are trained on Leela's scores with a
/// 300 scale; measured against Kiwibirdie's older networks (whose scale the search margins were
/// tuned on) they come out 1 / 0.543 too large, so the output is multiplied by 400 * 0.543.
const SCALE: f32 = 217.0;
/// The pairwise product a*b (each 0..=255) is stored as (a*b) >> 9, so 1.0 is this value.
const FT_ONE: f32 = (QA * QA) as f32 / 512.0;
pub const NET_BYTES: usize = (INPUTS * HIDDEN + HIDDEN) * 2
    + BUCKETS * L2 * HIDDEN
    + (BUCKETS * L2 + BUCKETS * L3 * L2 + BUCKETS * L3 + BUCKETS * L3 + BUCKETS) * 4;

/// King zone by king square, seen from the king's own side: files a-d of each rank from
/// rank 1 (files e-h mirror them). The same tables as trainer/kiwi-bullet/src/bin/deep.rs.
#[rustfmt::skip]
const LAYOUT_4: [usize; 32] = [
    0, 0, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
];
#[rustfmt::skip]
const LAYOUT_10: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];
const KING_BUCKET: [usize; 64] = {
    let layout = if KB == 10 { &LAYOUT_10 } else { &LAYOUT_4 };
    let mut t = [0usize; 64];
    let mut sq = 0;
    while sq < 64 {
        let file = sq % 8;
        t[sq] = layout[sq / 8 * 4 + if file >= 4 { 7 - file } else { file }];
        sq += 1;
    }
    t
};

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct L1Row([i8; 4 * L2]);
const _: () = assert!(L2 == 16 && L3 == 32);

#[repr(C, align(64))]
pub struct Network {
    ft_w: [[i16; HIDDEN]; INPUTS],
    ft_b: [i16; HIDDEN],
    /// [bucket][group of four inputs][neuron * 4 + input within the group]. The inputs are the
    /// side to move's HALF products, then the other side's. Grouped this way so that groups
    /// whose four inputs are all zero (most of them) can be skipped.
    l1_w: [[L1Row; HIDDEN / 4]; BUCKETS],
    l1_b: [[f32; L2]; BUCKETS],
    /// [bucket][input neuron][output neuron]
    l2_w: [[[f32; L3]; L2]; BUCKETS],
    l2_b: [[f32; L3]; BUCKETS],
    l3_w: [[f32; L3]; BUCKETS],
    l3_b: [f32; BUCKETS],
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub v: [[i16; HIDDEN]; 2],
}

impl Accumulator {
    pub fn zero() -> Accumulator {
        Accumulator { v: [[0; HIDDEN]; 2] }
    }
}

static EMBEDDED: &[u8] = include_bytes!("../nets/kiwi.nnue");
static mut NET: *const Network = std::ptr::null();
static mut EMBEDDED_NET: *const Network = std::ptr::null();
/// The last network loaded from a file and its path: loading the same file again reuses it.
static mut FILE_NET: (*const Network, String) = (std::ptr::null(), String::new());

fn parse(bytes: &[u8]) -> Result<Box<Network>, String> {
    // bullet pads the file to a multiple of 64 bytes.
    if bytes.len() != NET_BYTES && bytes.len() != NET_BYTES.div_ceil(64) * 64 {
        return Err(format!("network file has {} bytes, expected {}", bytes.len(), NET_BYTES));
    }
    let mut net: Box<Network> = unsafe {
        let layout = std::alloc::Layout::new::<Network>();
        let ptr = std::alloc::alloc_zeroed(layout);
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(ptr as *mut Network)
    };
    let mut pos = 0;
    let next16 = |pos: &mut usize| {
        let v = i16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
        *pos += 2;
        v
    };
    let nextf = |pos: &mut usize| {
        let v = f32::from_le_bytes([bytes[*pos], bytes[*pos + 1], bytes[*pos + 2], bytes[*pos + 3]]);
        *pos += 4;
        v
    };
    for f in 0..INPUTS {
        for i in 0..HIDDEN {
            net.ft_w[f][i] = next16(&mut pos);
        }
    }
    for i in 0..HIDDEN {
        net.ft_b[i] = next16(&mut pos);
    }
    for b in 0..BUCKETS {
        for j in 0..L2 {
            for i in 0..HIDDEN {
                net.l1_w[b][i / 4].0[j * 4 + i % 4] = bytes[pos] as i8;
                pos += 1;
            }
        }
    }
    for b in 0..BUCKETS {
        for j in 0..L2 {
            net.l1_b[b][j] = nextf(&mut pos);
        }
    }
    for b in 0..BUCKETS {
        for k in 0..L3 {
            for j in 0..L2 {
                net.l2_w[b][j][k] = nextf(&mut pos);
            }
        }
    }
    for b in 0..BUCKETS {
        for k in 0..L3 {
            net.l2_b[b][k] = nextf(&mut pos);
        }
    }
    for b in 0..BUCKETS {
        for k in 0..L3 {
            net.l3_w[b][k] = nextf(&mut pos);
        }
    }
    for b in 0..BUCKETS {
        net.l3_b[b] = nextf(&mut pos);
    }
    debug_assert_eq!(pos, NET_BYTES);
    Ok(net)
}

/// Loads the network embedded in the binary, if there is one. Returns true when NNUE is active.
/// The built-in network is unpacked once and kept, so switching back to it costs no memory.
pub fn init_embedded() -> bool {
    unsafe {
        if EMBEDDED_NET.is_null() {
            match parse(EMBEDDED) {
                Ok(net) => EMBEDDED_NET = Box::leak(net),
                Err(_) => return false,
            }
        }
        NET = EMBEDDED_NET;
    }
    true
}

/// Loads a network from disk (must be called before any search threads start).
pub fn load_file(path: &str) -> Result<(), String> {
    unsafe {
        let cached = &*std::ptr::addr_of!(FILE_NET);
        if !cached.0.is_null() && cached.1 == path {
            NET = cached.0;
            return Ok(());
        }
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path, e))?;
    let net = parse(&bytes)?;
    unsafe {
        NET = Box::leak(net);
        FILE_NET = (NET, path.to_string());
    }
    Ok(())
}

/// Switches to the handcrafted evaluation.
pub fn disable() {
    unsafe { NET = std::ptr::null() };
}

#[inline(always)]
pub fn enabled() -> bool {
    unsafe { !NET.is_null() }
}

#[inline(always)]
fn net() -> &'static Network {
    unsafe { &*NET }
}

/// How perspective `p` sees the board when its king is on `ksq`:
/// (offset of the king bucket's weights, value to XOR onto every square).
#[inline(always)]
fn view(ksq: usize, p: usize) -> (usize, usize) {
    let rank_flip = if p == WHITE { 0 } else { 56 };
    if KB == 1 {
        return (0, rank_flip);
    }
    let k = ksq ^ rank_flip;
    let file_flip = if k & 7 >= 4 { 7 } else { 0 };
    (KING_BUCKET[k] * 768, rank_flip ^ file_flip)
}

#[inline(always)]
fn king_sq(pos: &Position, c: usize) -> usize {
    (pos.pieces[KING] & pos.colors[c]).trailing_zeros() as usize
}

/// Feature index of a piece for perspective `p` under view `v`.
#[inline(always)]
fn feat(v: (usize, usize), p: usize, piece: u8, sq: usize) -> usize {
    let c = (piece / 6) as usize;
    let pt = (piece % 6) as usize;
    v.0 + (c ^ p) * 384 + pt * 64 + (sq ^ v.1)
}

fn refresh_side(acc: &mut Accumulator, pos: &Position, p: usize) {
    let n = net();
    let v = view(king_sq(pos, p), p);
    let dst = &mut acc.v[p];
    *dst = n.ft_b;
    let mut occ = pos.occ();
    while occ != 0 {
        let sq = occ.trailing_zeros() as usize;
        occ &= occ - 1;
        let w = &n.ft_w[feat(v, p, pos.board[sq], sq)];
        for i in 0..HIDDEN {
            dst[i] = dst[i].wrapping_add(w[i]);
        }
    }
}

pub fn refresh(acc: &mut Accumulator, pos: &Position) {
    refresh_side(acc, pos, WHITE);
    refresh_side(acc, pos, BLACK);
}

/// Refresh cache: for every perspective, king zone and mirror state, the accumulator of the
/// last position that was built there, together with that position's pieces. Building a
/// new accumulator for the same zone then only needs the pieces that differ, instead of
/// adding up every piece on the board. The result is exactly the same numbers.
#[repr(C, align(64))]
struct CacheEntry {
    acc: [i16; HIDDEN],
    pieces: [u64; 6],
    colors: [u64; 2],
}

pub struct AccCache {
    entries: Vec<CacheEntry>,
    /// Address of the network the entries were built from (0 = none yet).
    net: usize,
}

impl AccCache {
    pub fn new() -> AccCache {
        AccCache { entries: Vec::new(), net: 0 }
    }
    fn reset(&mut self) {
        let bias = net().ft_b;
        self.entries = (0..2 * KB * 2).map(|_| CacheEntry { acc: bias, pieces: [0; 6], colors: [0; 2] }).collect();
        self.net = unsafe { NET } as usize;
    }
}

fn refresh_side_cached(acc: &mut Accumulator, pos: &Position, p: usize, cache: &mut AccCache) {
    if cache.net != unsafe { NET } as usize {
        cache.reset();
    }
    let n = net();
    let v = view(king_sq(pos, p), p);
    let mirrored = (v.1 & 7 != 0) as usize;
    let e = &mut cache.entries[(p * KB + v.0 / 768) * 2 + mirrored];
    for c in 0..2 {
        for pt in 0..6 {
            let old = e.pieces[pt] & e.colors[c];
            let new = pos.pieces[pt] & pos.colors[c];
            let piece = (c * 6 + pt) as u8;
            let mut gone = old & !new;
            while gone != 0 {
                let sq = gone.trailing_zeros() as usize;
                gone &= gone - 1;
                let w = &n.ft_w[feat(v, p, piece, sq)];
                for i in 0..HIDDEN {
                    e.acc[i] = e.acc[i].wrapping_sub(w[i]);
                }
            }
            let mut come = new & !old;
            while come != 0 {
                let sq = come.trailing_zeros() as usize;
                come &= come - 1;
                let w = &n.ft_w[feat(v, p, piece, sq)];
                for i in 0..HIDDEN {
                    e.acc[i] = e.acc[i].wrapping_add(w[i]);
                }
            }
        }
    }
    e.pieces = pos.pieces;
    e.colors = pos.colors;
    acc.v[p] = e.acc;
}

pub fn refresh_cached(acc: &mut Accumulator, pos: &Position, cache: &mut AccCache) {
    refresh_side_cached(acc, pos, WHITE, cache);
    refresh_side_cached(acc, pos, BLACK, cache);
}

/// Computes `child` from `parent` for move `m`, played in `pos` and leading to `after`.
/// With a `cache`, a king move into another zone is rebuilt from the refresh cache.
#[inline]
pub fn update(
    parent: &Accumulator,
    child: &mut Accumulator,
    pos: &Position,
    after: &Position,
    m: Move,
    mut cache: Option<&mut AccCache>,
) {
    let n = net();
    let from = m.from();
    let to = m.to();
    let pc = pos.board[from];
    let us = (pc / 6) as usize;
    let placed = if m.is_promo() { (us * 6) as u8 + m.promo_pt() as u8 } else { pc };
    let king_moved = KB > 1 && (pc % 6) as usize == KING;

    for p in 0..2 {
        let v = view(king_sq(pos, p), p);
        if king_moved && p == us && view(to, p) != v {
            match cache.as_deref_mut() {
                Some(c) => refresh_side_cached(child, after, p, c),
                None => refresh_side(child, after, p),
            }
            continue;
        }
        let s1 = &n.ft_w[feat(v, p, pc, from)];
        let a1 = &n.ft_w[feat(v, p, placed, to)];
        let (src, dst) = (&parent.v[p], &mut child.v[p]);
        if m.is_castle() {
            let rook = (us * 6) as u8 + ROOK as u8;
            let (rf, rt) = if m.flag() == F_KCASTLE { (to + 1, to - 1) } else { (to - 2, to + 1) };
            let s2 = &n.ft_w[feat(v, p, rook, rf)];
            let a2 = &n.ft_w[feat(v, p, rook, rt)];
            for i in 0..HIDDEN {
                dst[i] = src[i].wrapping_add(a1[i]).wrapping_sub(s1[i]).wrapping_add(a2[i]).wrapping_sub(s2[i]);
            }
        } else if m.is_capture() {
            let (cap_pc, cap_sq) =
                if m.is_ep() { (((us ^ 1) * 6) as u8, to ^ 8) } else { (pos.board[to], to) };
            let s2 = &n.ft_w[feat(v, p, cap_pc, cap_sq)];
            for i in 0..HIDDEN {
                dst[i] = src[i].wrapping_add(a1[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
            }
        } else {
            for i in 0..HIDDEN {
                dst[i] = src[i].wrapping_add(a1[i]).wrapping_sub(s1[i]);
            }
        }
    }
}

/// For every 8-bit mask, the positions of its set bits (used to list non-empty input groups
/// without branching).
static NNZ_LUT: [[u16; 8]; 256] = {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut bit, mut k) = (0, 0);
        while bit < 8 {
            if m & (1 << bit) != 0 {
                t[m][k] = bit as u16;
                k += 1;
            }
            bit += 1;
        }
        m += 1;
    }
    t
};

/// First-layer output for one perspective: clipped ReLU of both halves, multiplied pairwise,
/// as bytes 0..=127 (FT_ONE is 1.0), written to `out`. Also appends to `idx` the numbers of
/// the groups of four output bytes that are not all zero (`first_group` is the number of the
/// first group written here). `idx` must have room for 8 entries beyond the true count.
#[inline(always)]
unsafe fn pairwise(acc: &[i16; HIDDEN], out: *mut u8, first_group: usize, idx: *mut u16, cnt: &mut usize) {
    #[cfg(target_feature = "avx2")]
    {
        use core::arch::x86_64::*;
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut i = 0;
        while i < HALF {
            let load = |k: usize| _mm256_load_si256(acc.as_ptr().add(k) as *const __m256i);
            let clip = |v| _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            // (a << 7) * b >> 16 = a * b >> 9
            let p0 = _mm256_mulhi_epi16(_mm256_slli_epi16(clip(load(i)), 7), clip(load(i + HALF)));
            let p1 = _mm256_mulhi_epi16(_mm256_slli_epi16(clip(load(i + 16)), 7), clip(load(i + 16 + HALF)));
            // packus works within 128-bit lanes; put the bytes back in order.
            let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0b11_01_10_00);
            _mm256_store_si256(out.add(i) as *mut __m256i, packed);
            // bytes are <= 127, so a group of four is non-empty exactly when it is > 0 as an i32
            let m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(packed, zero))) as usize;
            let lut = _mm_loadu_si128(NNZ_LUT.get_unchecked(m).as_ptr() as *const __m128i);
            let base = _mm_set1_epi16((first_group + i / 4) as i16);
            _mm_storeu_si128(idx.add(*cnt) as *mut __m128i, _mm_add_epi16(lut, base));
            *cnt += m.count_ones() as usize;
            i += 32;
        }
    }
    #[cfg(not(target_feature = "avx2"))]
    for i in 0..HALF {
        let a = (acc[i] as i32).clamp(0, QA);
        let b = (acc[i + HALF] as i32).clamp(0, QA);
        *out.add(i) = ((a * b) >> 9) as u8;
        if i % 4 == 3 && (0..4).any(|t| *out.add(i - t) != 0) {
            *idx.add(*cnt) = (first_group + i / 4) as u16;
            *cnt += 1;
        }
    }
}

#[repr(C, align(64))]
struct FtOut(std::mem::MaybeUninit<[u8; HIDDEN]>);

#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
fn screlu(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}

/// The network's output for the side to move, before scaling to centipawns.
#[inline(always)]
pub fn raw_output(acc: &Accumulator, pos: &Position) -> f32 {
    let n = net();
    let stm = pos.stm as usize;
    let bucket = ((pos.occ().count_ones() as usize).clamp(2, 32) - 2) / 4;
    let mut x = FtOut(std::mem::MaybeUninit::uninit());
    let xp = x.0.as_mut_ptr() as *mut u8;
    // numbers of the groups of four inputs that are not all zero (with slack for the last write)
    let mut idx = [0u16; HIDDEN / 4 + 8];
    let mut cnt = 0usize;
    unsafe {
        pairwise(&acc.v[stm], xp, 0, idx.as_mut_ptr(), &mut cnt);
        pairwise(&acc.v[stm ^ 1], xp.add(HALF), HALF / 4, idx.as_mut_ptr(), &mut cnt);
    }
    let l1_scale = 1.0 / (FT_ONE * QB as f32);

    #[cfg(target_feature = "avx2")]
    unsafe {
        use core::arch::x86_64::*;
        // Layer 1, sparse: only the non-empty groups of four inputs are multiplied, into four
        // separate running sums so the processor can work on several at once.
        let zero = _mm256_setzero_si256();
        let xi = xp as *const i32;
        let rows = n.l1_w[bucket].as_ptr();
        #[cfg(not(target_feature = "avxvnni"))]
        let ones = _mm256_set1_epi16(1);
        let mut acc = [zero; 8];
        macro_rules! add_group {
            ($slot:expr, $c:expr) => {{
                let c = $c as usize;
                let inp = _mm256_set1_epi32(*xi.add(c));
                let w = (*rows.add(c)).0.as_ptr() as *const __m256i;
                #[cfg(target_feature = "avxvnni")]
                {
                    acc[2 * $slot] = _mm256_dpbusd_avx_epi32(acc[2 * $slot], inp, _mm256_load_si256(w));
                    acc[2 * $slot + 1] = _mm256_dpbusd_avx_epi32(acc[2 * $slot + 1], inp, _mm256_load_si256(w.add(1)));
                }
                #[cfg(not(target_feature = "avxvnni"))]
                {
                    // inputs <= 127 and |weights| <= 127, so the pair sums fit in 16 bits
                    acc[2 * $slot] = _mm256_add_epi32(acc[2 * $slot], _mm256_madd_epi16(_mm256_maddubs_epi16(inp, _mm256_load_si256(w)), ones));
                    acc[2 * $slot + 1] = _mm256_add_epi32(acc[2 * $slot + 1], _mm256_madd_epi16(_mm256_maddubs_epi16(inp, _mm256_load_si256(w.add(1))), ones));
                }
            }};
        }
        let mut k = 0;
        while k + 4 <= cnt {
            add_group!(0, *idx.get_unchecked(k));
            add_group!(1, *idx.get_unchecked(k + 1));
            add_group!(2, *idx.get_unchecked(k + 2));
            add_group!(3, *idx.get_unchecked(k + 3));
            k += 4;
        }
        while k < cnt {
            add_group!(0, *idx.get_unchecked(k));
            k += 1;
        }
        let s0 = _mm256_add_epi32(_mm256_add_epi32(acc[0], acc[2]), _mm256_add_epi32(acc[4], acc[6]));
        let s1 = _mm256_add_epi32(_mm256_add_epi32(acc[1], acc[3]), _mm256_add_epi32(acc[5], acc[7]));
        let fzero = _mm256_setzero_ps();
        let fone = _mm256_set1_ps(1.0);
        let act = |v: __m256| {
            let c = _mm256_min_ps(_mm256_max_ps(v, fzero), fone);
            _mm256_mul_ps(c, c)
        };
        let sc = _mm256_set1_ps(l1_scale);
        let b1 = n.l1_b[bucket].as_ptr();
        let mut h1 = [0f32; L2];
        _mm256_storeu_ps(h1.as_mut_ptr(), act(_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s0), sc), _mm256_loadu_ps(b1))));
        _mm256_storeu_ps(h1.as_mut_ptr().add(8), act(_mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s1), sc), _mm256_loadu_ps(b1.add(8)))));
        // Layer 2: 16 -> 32, one input at a time into four vectors of eight outputs.
        let b2 = n.l2_b[bucket].as_ptr();
        let mut o = [_mm256_loadu_ps(b2), _mm256_loadu_ps(b2.add(8)), _mm256_loadu_ps(b2.add(16)), _mm256_loadu_ps(b2.add(24))];
        for j in 0..L2 {
            let hj = _mm256_set1_ps(h1[j]);
            let w = n.l2_w[bucket][j].as_ptr();
            for (q, oq) in o.iter_mut().enumerate() {
                *oq = _mm256_add_ps(*oq, _mm256_mul_ps(hj, _mm256_loadu_ps(w.add(8 * q))));
            }
        }
        // Layer 3: 32 -> 1
        let w3 = n.l3_w[bucket].as_ptr();
        let mut t = fzero;
        for (q, oq) in o.iter().enumerate() {
            t = _mm256_add_ps(t, _mm256_mul_ps(act(*oq), _mm256_loadu_ps(w3.add(8 * q))));
        }
        let t = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
        let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
        let t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
        return _mm_cvtss_f32(t) + n.l3_b[bucket];
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        let mut sums = [0i32; L2];
        for c in 0..HIDDEN / 4 {
            let row = &n.l1_w[bucket][c].0;
            for t in 0..4 {
                let v = unsafe { *xp.add(c * 4 + t) } as i32;
                if v != 0 {
                    for j in 0..L2 {
                        sums[j] += v * row[j * 4 + t] as i32;
                    }
                }
            }
        }
        let mut o = n.l2_b[bucket];
        for j in 0..L2 {
            let h = screlu(sums[j] as f32 * l1_scale + n.l1_b[bucket][j]);
            for k in 0..L3 {
                o[k] += h * n.l2_w[bucket][j][k];
            }
        }
        let mut out = n.l3_b[bucket];
        for k in 0..L3 {
            out += screlu(o[k]) * n.l3_w[bucket][k];
        }
        out
    }
}

/// Evaluation in centipawns from the side to move's point of view.
#[inline]
pub fn evaluate(acc: &Accumulator, pos: &Position) -> i32 {
    (raw_output(acc, pos) * SCALE) as i32
}

// ---------------------------------------------------------------------------
// Handcrafted fallback evaluation (material + piece-square tables). It is only used to
// bootstrap the very first generation of training data, before any network exists.
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const PST: [[i32; 64]; 7] = [
    [ // pawn
      0,  0,  0,  0,  0,  0,  0,  0,
     50, 50, 50, 50, 50, 50, 50, 50,
     10, 10, 20, 30, 30, 20, 10, 10,
      5,  5, 10, 25, 25, 10,  5,  5,
      0,  0,  0, 20, 20,  0,  0,  0,
      5, -5,-10,  0,  0,-10, -5,  5,
      5, 10, 10,-20,-20, 10, 10,  5,
      0,  0,  0,  0,  0,  0,  0,  0],
    [ // knight
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50],
    [ // bishop
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20],
    [ // rook
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0],
    [ // queen
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20],
    [ // king, middlegame
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20],
    [ // king, endgame
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50],
];

pub fn hce(pos: &Position) -> i32 {
    const VAL: [i32; 6] = [100, 320, 330, 500, 900, 0];
    const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    let mut phase = 0;
    let mut occ = pos.occ();
    while occ != 0 {
        let sq = occ.trailing_zeros() as usize;
        occ &= occ - 1;
        let pc = pos.board[sq] as usize;
        let c = pc / 6;
        let pt = pc % 6;
        let idx = if c == WHITE { sq ^ 56 } else { sq };
        phase += PHASE[pt];
        if pt == KING {
            mg[c] += PST[5][idx];
            eg[c] += PST[6][idx];
        } else {
            let v = VAL[pt] + PST[pt][idx];
            mg[c] += v;
            eg[c] += v;
        }
    }
    for c in 0..2 {
        if (pos.pieces[BISHOP] & pos.colors[c]).count_ones() >= 2 {
            mg[c] += 30;
            eg[c] += 40;
        }
    }
    let phase = phase.min(24);
    let us = pos.stm as usize;
    let m = mg[us] - mg[us ^ 1];
    let e = eg[us] - eg[us ^ 1];
    (m * phase + e * (24 - phase)) / 24 + 10
}
