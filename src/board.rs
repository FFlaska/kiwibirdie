//! Bitboard position representation, attack tables and move generation.
#![allow(static_mut_refs)]

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NO_PIECE: u8 = 12;
pub const NO_SQ: u8 = 64;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Move flags
pub const F_QUIET: u16 = 0;
pub const F_DOUBLE: u16 = 1;
pub const F_KCASTLE: u16 = 2;
pub const F_QCASTLE: u16 = 3;
pub const F_CAPTURE: u16 = 4;
pub const F_EP: u16 = 5;
pub const F_PROMO: u16 = 8; // + (piece type - 1)

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);
    #[inline(always)]
    pub fn new(from: usize, to: usize, flag: u16) -> Move {
        Move(from as u16 | ((to as u16) << 6) | (flag << 12))
    }
    #[inline(always)]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline(always)]
    pub fn to(self) -> usize {
        ((self.0 >> 6) & 63) as usize
    }
    #[inline(always)]
    pub fn flag(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub fn is_none(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub fn is_capture(self) -> bool {
        self.flag() & 4 != 0
    }
    #[inline(always)]
    pub fn is_promo(self) -> bool {
        self.flag() & 8 != 0
    }
    #[inline(always)]
    pub fn promo_pt(self) -> usize {
        (self.flag() & 3) as usize + 1
    }
    #[inline(always)]
    pub fn is_ep(self) -> bool {
        self.flag() == F_EP
    }
    #[inline(always)]
    pub fn is_castle(self) -> bool {
        self.flag() == F_KCASTLE || self.flag() == F_QCASTLE
    }
    /// Neither a capture nor a promotion.
    #[inline(always)]
    pub fn is_quiet(self) -> bool {
        self.flag() & 12 == 0
    }
    pub fn to_uci(self) -> String {
        if self.is_none() {
            return "0000".to_string();
        }
        let mut s = String::new();
        s.push_str(&sq_name(self.from()));
        s.push_str(&sq_name(self.to()));
        if self.is_promo() {
            s.push(['n', 'b', 'r', 'q'][self.promo_pt() - 1]);
        }
        s
    }
}

pub fn sq_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq & 7) as u8) as char, (b'1' + (sq >> 3) as u8) as char)
}

pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList { moves: [Move::NONE; 256], len: 0 }
    }
    #[inline(always)]
    fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

static mut KNIGHT_ATT: [u64; 64] = [0; 64];
static mut KING_ATT: [u64; 64] = [0; 64];
static mut PAWN_ATT: [[u64; 64]; 2] = [[0; 64]; 2];
static mut ROOK_MASK: [u64; 64] = [0; 64];
static mut BISHOP_MASK: [u64; 64] = [0; 64];
static mut ROOK_OFF: [usize; 64] = [0; 64];
static mut BISHOP_OFF: [usize; 64] = [0; 64];
static mut SLIDERS: Vec<u64> = Vec::new();
static mut Z_PIECE: [[u64; 64]; 12] = [[0; 64]; 12];
static mut Z_CASTLE: [u64; 16] = [0; 16];
static mut Z_EP: [u64; 8] = [0; 8];
static mut Z_SIDE: u64 = 0;
static mut CASTLE_MASK: [u8; 64] = [15; 64];
static INIT: std::sync::Once = std::sync::Once::new();

#[inline(always)]
fn pext(a: u64, m: u64) -> u64 {
    #[cfg(target_feature = "bmi2")]
    unsafe {
        core::arch::x86_64::_pext_u64(a, m)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        let mut res = 0u64;
        let mut m = m;
        let mut bit = 1u64;
        while m != 0 {
            let low = m & m.wrapping_neg();
            if a & low != 0 {
                res |= bit;
            }
            bit <<= 1;
            m &= m - 1;
        }
        res
    }
}

fn ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut att = 0u64;
    for &(df, dr) in dirs {
        let mut f = (sq & 7) as i32 + df;
        let mut r = (sq >> 3) as i32 + dr;
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let b = 1u64 << (r * 8 + f);
            att |= b;
            if occ & b != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    att
}

fn step_attacks(sq: usize, steps: &[(i32, i32)]) -> u64 {
    let mut att = 0u64;
    for &(df, dr) in steps {
        let f = (sq & 7) as i32 + df;
        let r = (sq >> 3) as i32 + dr;
        if (0..8).contains(&f) && (0..8).contains(&r) {
            att |= 1u64 << (r * 8 + f);
        }
    }
    att
}

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (-1, 1), (1, -1), (-1, -1)];

pub fn init() {
    INIT.call_once(|| unsafe {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            seed = seed.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        for p in 0..12 {
            for s in 0..64 {
                Z_PIECE[p][s] = rnd();
            }
        }
        for c in 0..16 {
            Z_CASTLE[c] = rnd();
        }
        for f in 0..8 {
            Z_EP[f] = rnd();
        }
        Z_SIDE = rnd();

        let mut table: Vec<u64> = Vec::new();
        for sq in 0..64 {
            KNIGHT_ATT[sq] = step_attacks(
                sq,
                &[(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)],
            );
            KING_ATT[sq] = step_attacks(
                sq,
                &[(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)],
            );
            PAWN_ATT[WHITE][sq] = step_attacks(sq, &[(1, 1), (-1, 1)]);
            PAWN_ATT[BLACK][sq] = step_attacks(sq, &[(1, -1), (-1, -1)]);

            let f = sq & 7;
            let r = sq >> 3;
            let mut edges = 0u64;
            if r != 0 {
                edges |= 0xFF;
            }
            if r != 7 {
                edges |= 0xFF00_0000_0000_0000;
            }
            if f != 0 {
                edges |= 0x0101_0101_0101_0101;
            }
            if f != 7 {
                edges |= 0x8080_8080_8080_8080;
            }
            for (is_rook, dirs) in [(true, &ROOK_DIRS), (false, &BISHOP_DIRS)] {
                let mask = ray_attacks(sq, 0, dirs) & !edges;
                let off = table.len();
                let n = 1usize << mask.count_ones();
                table.resize(off + n, 0);
                let mut sub = 0u64;
                loop {
                    table[off + pext(sub, mask) as usize] = ray_attacks(sq, sub, dirs);
                    sub = sub.wrapping_sub(mask) & mask;
                    if sub == 0 {
                        break;
                    }
                }
                if is_rook {
                    ROOK_MASK[sq] = mask;
                    ROOK_OFF[sq] = off;
                } else {
                    BISHOP_MASK[sq] = mask;
                    BISHOP_OFF[sq] = off;
                }
            }
        }
        SLIDERS = table;

        CASTLE_MASK[0] = 15 & !2; // a1: white queenside
        CASTLE_MASK[7] = 15 & !1; // h1: white kingside
        CASTLE_MASK[4] = 15 & !3; // e1
        CASTLE_MASK[56] = 15 & !8; // a8
        CASTLE_MASK[63] = 15 & !4; // h8
        CASTLE_MASK[60] = 15 & !12; // e8
    });
}

#[inline(always)]
pub fn knight_att(sq: usize) -> u64 {
    unsafe { KNIGHT_ATT[sq] }
}
#[inline(always)]
pub fn king_att(sq: usize) -> u64 {
    unsafe { KING_ATT[sq] }
}
#[inline(always)]
pub fn pawn_att(color: usize, sq: usize) -> u64 {
    unsafe { PAWN_ATT[color][sq] }
}
#[inline(always)]
pub fn rook_att(sq: usize, occ: u64) -> u64 {
    unsafe { *SLIDERS.get_unchecked(ROOK_OFF[sq] + pext(occ, ROOK_MASK[sq]) as usize) }
}
#[inline(always)]
pub fn bishop_att(sq: usize, occ: u64) -> u64 {
    unsafe { *SLIDERS.get_unchecked(BISHOP_OFF[sq] + pext(occ, BISHOP_MASK[sq]) as usize) }
}

#[inline(always)]
fn pop_lsb(bb: &mut u64) -> usize {
    let s = bb.trailing_zeros() as usize;
    *bb &= *bb - 1;
    s
}

// ---------------------------------------------------------------------------
// Position
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Position {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    /// color * 6 + piece type, or NO_PIECE
    pub board: [u8; 64],
    pub hash: u64,
    pub stm: u8,
    /// bit 0: white O-O, 1: white O-O-O, 2: black O-O, 3: black O-O-O
    pub castling: u8,
    pub ep: u8,
    pub halfmove: u8,
}

impl Position {
    pub fn startpos() -> Position {
        Position::from_fen(START_FEN).unwrap()
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        init();
        let mut p = Position {
            pieces: [0; 6],
            colors: [0; 2],
            board: [NO_PIECE; 64],
            hash: 0,
            stm: 0,
            castling: 0,
            ep: NO_SQ,
            halfmove: 0,
        };
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return Err("FEN needs at least a board and a side to move".into());
        }
        let mut rank = 7i32;
        let mut file = 0i32;
        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    if file != 8 {
                        return Err("FEN rank does not have 8 squares".into());
                    }
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += ch as i32 - '0' as i32;
                    if file > 8 {
                        return Err("FEN rank has more than 8 squares".into());
                    }
                }
                _ => {
                    let pt = match ch.to_ascii_lowercase() {
                        'p' => PAWN,
                        'n' => KNIGHT,
                        'b' => BISHOP,
                        'r' => ROOK,
                        'q' => QUEEN,
                        'k' => KING,
                        _ => return Err(format!("bad piece '{}' in FEN", ch)),
                    };
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err("FEN board is malformed".into());
                    }
                    let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    p.put(color, pt, (rank * 8 + file) as usize);
                    file += 1;
                }
            }
        }
        if rank != 0 || file != 8 {
            return Err("FEN board needs 8 ranks of 8 squares".into());
        }
        if p.pieces[PAWN] & 0xFF00_0000_0000_00FF != 0 {
            return Err("pawn on the first or last rank".into());
        }
        if (p.pieces[KING] & p.colors[WHITE]).count_ones() != 1
            || (p.pieces[KING] & p.colors[BLACK]).count_ones() != 1
        {
            return Err("each side needs exactly one king".into());
        }
        p.stm = match parts[1] {
            "w" => 0,
            "b" => 1,
            _ => return Err("side to move must be w or b".into()),
        };
        if let Some(c) = parts.get(2) {
            for ch in c.chars() {
                match ch {
                    'K' if p.board[4] == 5 && p.board[7] == 3 => p.castling |= 1,
                    'Q' if p.board[4] == 5 && p.board[0] == 3 => p.castling |= 2,
                    'k' if p.board[60] == 11 && p.board[63] == 9 => p.castling |= 4,
                    'q' if p.board[60] == 11 && p.board[56] == 9 => p.castling |= 8,
                    _ => {}
                }
            }
        }
        if let Some(e) = parts.get(3) {
            let b = e.as_bytes();
            if b.len() == 2 && (b'a'..=b'h').contains(&b[0]) && (b'1'..=b'8').contains(&b[1]) {
                let sq = ((b[1] - b'1') * 8 + (b[0] - b'a')) as usize;
                let us = p.stm as usize;
                if pawn_att(us ^ 1, sq) & p.pieces[PAWN] & p.colors[us] != 0 {
                    p.ep = sq as u8;
                }
            }
        }
        if let Some(h) = parts.get(4) {
            p.halfmove = h.parse::<u32>().map_err(|_| format!("bad half-move counter '{}'", h))?.min(200) as u8;
        }
        unsafe {
            if p.stm == 1 {
                p.hash ^= Z_SIDE;
            }
            p.hash ^= Z_CASTLE[p.castling as usize];
            if p.ep != NO_SQ {
                p.hash ^= Z_EP[(p.ep & 7) as usize];
            }
        }
        if p.attacked(p.king_sq(p.stm as usize ^ 1), p.stm as usize) {
            return Err("side not to move is in check".into());
        }
        Ok(p)
    }

    #[inline(always)]
    fn put(&mut self, color: usize, pt: usize, sq: usize) {
        let b = 1u64 << sq;
        self.pieces[pt] |= b;
        self.colors[color] |= b;
        self.board[sq] = (color * 6 + pt) as u8;
        self.hash ^= unsafe { Z_PIECE[color * 6 + pt][sq] };
    }

    #[inline(always)]
    fn remove(&mut self, color: usize, pt: usize, sq: usize) {
        let b = 1u64 << sq;
        self.pieces[pt] ^= b;
        self.colors[color] ^= b;
        self.board[sq] = NO_PIECE;
        self.hash ^= unsafe { Z_PIECE[color * 6 + pt][sq] };
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }

    #[inline(always)]
    pub fn king_sq(&self, color: usize) -> usize {
        (self.pieces[KING] & self.colors[color]).trailing_zeros() as usize
    }

    /// All pieces of both colours attacking `sq` given occupancy `occ`.
    #[inline]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        (pawn_att(BLACK, sq) & self.pieces[PAWN] & self.colors[WHITE])
            | (pawn_att(WHITE, sq) & self.pieces[PAWN] & self.colors[BLACK])
            | (knight_att(sq) & self.pieces[KNIGHT])
            | (king_att(sq) & self.pieces[KING])
            | (bishop_att(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]))
            | (rook_att(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]))
    }

    /// Is `sq` attacked by side `by`?
    #[inline]
    pub fn attacked(&self, sq: usize, by: usize) -> bool {
        let them = self.colors[by];
        if pawn_att(by ^ 1, sq) & self.pieces[PAWN] & them != 0 {
            return true;
        }
        if knight_att(sq) & self.pieces[KNIGHT] & them != 0 {
            return true;
        }
        if king_att(sq) & self.pieces[KING] & them != 0 {
            return true;
        }
        let occ = self.occ();
        if bishop_att(sq, occ) & (self.pieces[BISHOP] | self.pieces[QUEEN]) & them != 0 {
            return true;
        }
        rook_att(sq, occ) & (self.pieces[ROOK] | self.pieces[QUEEN]) & them != 0
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        let us = self.stm as usize;
        self.attacked(self.king_sq(us), us ^ 1)
    }

    #[inline]
    pub fn has_non_pawn(&self, color: usize) -> bool {
        self.colors[color] & !(self.pieces[PAWN] | self.pieces[KING]) != 0
    }

    pub fn insufficient_material(&self) -> bool {
        if self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN] != 0 {
            return false;
        }
        (self.pieces[KNIGHT] | self.pieces[BISHOP]).count_ones() <= 1
    }

    /// Plays `m` (must be pseudo-legal). Returns false if it leaves the mover in check;
    /// the position is then garbage, so callers work on a copy.
    #[inline]
    pub fn make(&mut self, m: Move) -> bool {
        let us = self.stm as usize;
        let them = us ^ 1;
        let from = m.from();
        let to = m.to();
        let flag = m.flag();
        let pt = (self.board[from] % 6) as usize;
        unsafe {
            self.hash ^= Z_SIDE;
            if self.ep != NO_SQ {
                self.hash ^= Z_EP[(self.ep & 7) as usize];
                self.ep = NO_SQ;
            }
            self.hash ^= Z_CASTLE[self.castling as usize];
        }
        self.halfmove = self.halfmove.saturating_add(1);
        if flag == F_EP {
            self.remove(them, PAWN, to ^ 8);
            self.halfmove = 0;
        } else if m.is_capture() {
            let cap = (self.board[to] % 6) as usize;
            self.remove(them, cap, to);
            self.halfmove = 0;
        }
        self.remove(us, pt, from);
        if m.is_promo() {
            self.put(us, m.promo_pt(), to);
        } else {
            self.put(us, pt, to);
        }
        if pt == PAWN {
            self.halfmove = 0;
            if flag == F_DOUBLE {
                let mid = (from + to) / 2;
                if pawn_att(us, mid) & self.pieces[PAWN] & self.colors[them] != 0 {
                    self.ep = mid as u8;
                    self.hash ^= unsafe { Z_EP[mid & 7] };
                }
            }
        } else if flag == F_KCASTLE {
            self.remove(us, ROOK, to + 1);
            self.put(us, ROOK, to - 1);
        } else if flag == F_QCASTLE {
            self.remove(us, ROOK, to - 2);
            self.put(us, ROOK, to + 1);
        }
        unsafe {
            self.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
            self.hash ^= Z_CASTLE[self.castling as usize];
        }
        self.stm ^= 1;
        !self.attacked(self.king_sq(us), them)
    }

    #[inline]
    pub fn make_null(&mut self) {
        unsafe {
            self.hash ^= Z_SIDE;
            if self.ep != NO_SQ {
                self.hash ^= Z_EP[(self.ep & 7) as usize];
                self.ep = NO_SQ;
            }
        }
        self.halfmove = self.halfmove.saturating_add(1);
        self.stm ^= 1;
    }

    /// Pseudo-legal move generation. With `noisy_only`, generates captures and queen promotions.
    pub fn gen(&self, list: &mut MoveList, noisy_only: bool) {
        let us = self.stm as usize;
        let them = us ^ 1;
        let own = self.colors[us];
        let opp = self.colors[them];
        let occ = own | opp;

        // Pawns
        let up: i32 = if us == WHITE { 8 } else { -8 };
        let (start_rank, promo_rank) = if us == WHITE { (1, 6) } else { (6, 1) };
        let mut pawns = self.pieces[PAWN] & own;
        while pawns != 0 {
            let from = pop_lsb(&mut pawns);
            let rank = from >> 3;
            let to = (from as i32 + up) as usize;
            let promoting = rank == promo_rank;
            if occ & (1u64 << to) == 0 {
                if promoting {
                    list.push(Move::new(from, to, F_PROMO + 3));
                    if !noisy_only {
                        list.push(Move::new(from, to, F_PROMO));
                        list.push(Move::new(from, to, F_PROMO + 2));
                        list.push(Move::new(from, to, F_PROMO + 1));
                    }
                } else if !noisy_only {
                    list.push(Move::new(from, to, F_QUIET));
                    if rank == start_rank {
                        let to2 = (to as i32 + up) as usize;
                        if occ & (1u64 << to2) == 0 {
                            list.push(Move::new(from, to2, F_DOUBLE));
                        }
                    }
                }
            }
            let mut caps = pawn_att(us, from) & opp;
            while caps != 0 {
                let to = pop_lsb(&mut caps);
                if promoting {
                    list.push(Move::new(from, to, F_PROMO + F_CAPTURE + 3));
                    if !noisy_only {
                        list.push(Move::new(from, to, F_PROMO + F_CAPTURE));
                        list.push(Move::new(from, to, F_PROMO + F_CAPTURE + 2));
                        list.push(Move::new(from, to, F_PROMO + F_CAPTURE + 1));
                    }
                } else {
                    list.push(Move::new(from, to, F_CAPTURE));
                }
            }
            if self.ep != NO_SQ && pawn_att(us, from) & (1u64 << self.ep) != 0 {
                list.push(Move::new(from, self.ep as usize, F_EP));
            }
        }

        let target = if noisy_only { opp } else { !own };
        for pt in KNIGHT..=KING {
            let mut bb = self.pieces[pt] & own;
            while bb != 0 {
                let from = pop_lsb(&mut bb);
                let mut att = match pt {
                    KNIGHT => knight_att(from),
                    BISHOP => bishop_att(from, occ),
                    ROOK => rook_att(from, occ),
                    QUEEN => bishop_att(from, occ) | rook_att(from, occ),
                    _ => king_att(from),
                } & target;
                while att != 0 {
                    let to = pop_lsb(&mut att);
                    let flag = if opp & (1u64 << to) != 0 { F_CAPTURE } else { F_QUIET };
                    list.push(Move::new(from, to, flag));
                }
            }
        }

        if !noisy_only {
            let (k, q, base) = if us == WHITE { (1u8, 2u8, 0usize) } else { (4, 8, 56) };
            if self.castling & k != 0
                && occ & (0x60u64 << base) == 0
                && !self.attacked(base + 4, them)
                && !self.attacked(base + 5, them)
            {
                list.push(Move::new(base + 4, base + 6, F_KCASTLE));
            }
            if self.castling & q != 0
                && occ & (0x0Eu64 << base) == 0
                && !self.attacked(base + 4, them)
                && !self.attacked(base + 3, them)
            {
                list.push(Move::new(base + 4, base + 2, F_QCASTLE));
            }
        }
    }

    /// Fully legal moves (slower; for UI, referee and root use).
    pub fn legal_moves(&self) -> Vec<Move> {
        let mut list = MoveList::new();
        self.gen(&mut list, false);
        list.as_slice()
            .iter()
            .copied()
            .filter(|&m| {
                let mut c = *self;
                c.make(m)
            })
            .collect()
    }

    /// Static exchange evaluation: does `m` win at least `threshold` centipawns?
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        const VAL: [i32; 13] = [100, 320, 330, 500, 900, 20000, 100, 320, 330, 500, 900, 20000, 0];
        if m.is_castle() || m.is_ep() || m.is_promo() {
            return threshold <= 0;
        }
        let from = m.from();
        let to = m.to();
        let mut swap = VAL[self.board[to] as usize] - threshold;
        if swap < 0 {
            return false;
        }
        swap = VAL[self.board[from] as usize] - swap;
        if swap <= 0 {
            return true;
        }
        let mut occ = self.occ() ^ (1u64 << from) ^ (1u64 << to);
        let mut stm = self.stm as usize;
        let mut attackers = self.attackers_to(to, occ);
        let diag = self.pieces[BISHOP] | self.pieces[QUEEN];
        let line = self.pieces[ROOK] | self.pieces[QUEEN];
        let mut res = 1;
        loop {
            stm ^= 1;
            attackers &= occ;
            let mine = attackers & self.colors[stm];
            if mine == 0 {
                break;
            }
            res ^= 1;
            let bb;
            if {
                let x = mine & self.pieces[PAWN];
                bb = x;
                x != 0
            } {
                swap = 100 - swap;
                if swap < res {
                    break;
                }
                occ ^= bb & bb.wrapping_neg();
                attackers |= bishop_att(to, occ) & diag;
            } else if mine & self.pieces[KNIGHT] != 0 {
                let x = mine & self.pieces[KNIGHT];
                swap = 320 - swap;
                if swap < res {
                    break;
                }
                occ ^= x & x.wrapping_neg();
            } else if mine & self.pieces[BISHOP] != 0 {
                let x = mine & self.pieces[BISHOP];
                swap = 330 - swap;
                if swap < res {
                    break;
                }
                occ ^= x & x.wrapping_neg();
                attackers |= bishop_att(to, occ) & diag;
            } else if mine & self.pieces[ROOK] != 0 {
                let x = mine & self.pieces[ROOK];
                swap = 500 - swap;
                if swap < res {
                    break;
                }
                occ ^= x & x.wrapping_neg();
                attackers |= rook_att(to, occ) & line;
            } else if mine & self.pieces[QUEEN] != 0 {
                let x = mine & self.pieces[QUEEN];
                swap = 900 - swap;
                if swap < res {
                    break;
                }
                occ ^= x & x.wrapping_neg();
                attackers |= (bishop_att(to, occ) & diag) | (rook_att(to, occ) & line);
            } else {
                // King: can only capture if the opponent has no attackers left.
                return if attackers & !self.colors[stm] != 0 { res ^ 1 != 0 } else { res != 0 };
            }
        }
        res != 0
    }

    pub fn perft(&self, depth: u32) -> u64 {
        let mut list = MoveList::new();
        self.gen(&mut list, false);
        let mut n = 0;
        for &m in list.as_slice() {
            let mut c = *self;
            if !c.make(m) {
                continue;
            }
            n += if depth <= 1 { 1 } else { c.perft(depth - 1) };
        }
        n
    }

    pub fn ascii(&self, flipped: bool) -> String {
        const CH: [char; 13] = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k', '.'];
        let mut s = String::new();
        for row in 0..8 {
            let rank = if flipped { row } else { 7 - row };
            s.push_str(&format!("  {} ", rank + 1));
            for col in 0..8 {
                let file = if flipped { 7 - col } else { col };
                s.push(' ');
                s.push(CH[self.board[rank * 8 + file] as usize]);
            }
            s.push('\n');
        }
        s.push_str(if flipped { "     h g f e d c b a\n" } else { "     a b c d e f g h\n" });
        s
    }
}
