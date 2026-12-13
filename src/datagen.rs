//! Self-play training data in Stockfish's binpack format (the same format as the Leela data),
//! written with the standard `sfbinpack` crate.
//!
//! Each game starts with a few random moves for variety and is then played out by the engine
//! at a fixed node budget. Every position after the random opening is written with the move
//! played, the search score (rescaled to the Leela data's scale) and the game result; the
//! trainer's own filter later keeps only the quiet positions, as it does for the Leela data.
//!
//!   kiwi gen --out DIR [--hours H] [--threads T] [--nodes N] [--seed S] [--scale X]
//!   kiwi gencheck FILE.binpack         read a file back and print counts and samples
//!   kiwi scalecheck FILE.binpack [--n N] [--nodes N]   Kiwi's scores against the file's scores

use crate::board::*;
use crate::search::{Limits, Searcher, MATE_BOUND, MAX_PLY};
use sfbinpack::chess::color::Color;
use sfbinpack::chess::coords::Square;
use sfbinpack::chess::piece::Piece;
use sfbinpack::chess::piecetype::PieceType;
use sfbinpack::chess::position::Position as SfPosition;
use sfbinpack::chess::r#move::{Move as SfMove, MoveType};
use sfbinpack::{CompressedTrainingDataEntryReader, CompressedTrainingDataEntryWriter, TrainingDataEntry};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) as usize * n) >> 32
    }
}

/// FEN of a Kiwi position (fullmove number supplied by the caller).
pub fn fen(pos: &Position, fullmove: u32) -> String {
    let chars = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
    let mut s = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            let pc = pos.board[rank * 8 + file];
            if pc == NO_PIECE {
                empty += 1;
            } else {
                if empty > 0 {
                    s.push_str(&empty.to_string());
                    empty = 0;
                }
                s.push(chars[pc as usize]);
            }
        }
        if empty > 0 {
            s.push_str(&empty.to_string());
        }
        if rank > 0 {
            s.push('/');
        }
    }
    s.push_str(if pos.stm as usize == WHITE { " w " } else { " b " });
    let mut c = String::new();
    for (bit, ch) in [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] {
        if pos.castling & bit != 0 {
            c.push(ch);
        }
    }
    s.push_str(if c.is_empty() { "-" } else { &c });
    s.push(' ');
    if pos.ep == NO_SQ {
        s.push('-');
    } else {
        s.push((b'a' + pos.ep % 8) as char);
        s.push((b'1' + pos.ep / 8) as char);
    }
    s.push_str(&format!(" {} {}", pos.halfmove, fullmove));
    s
}

/// Kiwi's move in binpack terms. Castling is written king-takes-rook, as Stockfish does.
fn to_sf(pos: &Position, m: Move) -> SfMove {
    let (from, to) = (m.from() as u32, m.to() as u32);
    if m.is_castle() {
        let rook = if m.flag() == F_KCASTLE { (to & !7) | 7 } else { to & !7 };
        return SfMove::new(Square::new(from), Square::new(rook), MoveType::Castle, Piece::none());
    }
    if m.is_ep() {
        return SfMove::new(Square::new(from), Square::new(to), MoveType::EnPassant, Piece::none());
    }
    if m.is_promo() {
        let pc = Piece::new(PieceType::from_ordinal(m.promo_pt() as u8), Color::from_ordinal(pos.stm));
        return SfMove::new(Square::new(from), Square::new(to), MoveType::Promotion, pc);
    }
    SfMove::new(Square::new(from), Square::new(to), MoveType::Normal, Piece::none())
}

/// Kiwi's search score (side to move) on the binpack's scale; 32002 (no score) for mates.
fn to_sf_score(score: i32, scale: f64) -> i16 {
    if score.abs() >= MATE_BOUND {
        return 32002;
    }
    ((score as f64 * scale).round() as i64).clamp(-31999, 31999) as i16
}

fn node_limits(nodes: u64) -> Limits {
    let mut l = Limits::infinite();
    l.depth = MAX_PLY as i32 - 1;
    l.soft_nodes = nodes;
    l.hard_nodes = nodes * 10;
    l
}

/// Plays one game; returns its entries (empty if the random opening was already decided).
/// With `verify`, checks after every move that the binpack position matches Kiwi's board.
fn play_game(searcher: &mut Searcher, rng: &mut Rng, nodes: u64, scale: f64, verify: bool) -> Vec<TrainingDataEntry> {
    let mut pos = Position::startpos();
    let mut hist: Vec<u64> = Vec::new();
    let random_plies = 8 + rng.below(2);
    for _ in 0..random_plies {
        let legal = pos.legal_moves();
        if legal.is_empty() {
            return Vec::new();
        }
        hist.push(pos.hash);
        pos.make(legal[rng.below(legal.len())]);
    }
    searcher.clear();
    let mut ply = random_plies as u16;
    let mut sf = SfPosition::from_fen(&fen(&pos, 1 + ply as u32 / 2)).expect("FEN not accepted by sfbinpack");

    let mut moves: Vec<(SfPosition, SfMove, i16, u16, u8)> = Vec::new(); // pos, move, score, ply, side to move
    let (mut win_streak, mut draw_streak, mut win_sign) = (0, 0, 0i32);
    let mut plies = 0;
    let result_white: i16; // 1 white wins, 0 draw, -1 black wins
    loop {
        let stm = pos.stm as usize;
        let legal = pos.legal_moves();
        if legal.is_empty() {
            result_white = if !pos.in_check() { 0 } else if stm == WHITE { -1 } else { 1 };
            break;
        }
        if pos.halfmove >= 100 || pos.insufficient_material() || hist.iter().filter(|&&h| h == pos.hash).count() >= 2 || plies >= 500 {
            result_white = 0;
            break;
        }
        let res = searcher.go(&pos, &hist, node_limits(nodes));
        let score = res.score;
        if plies == 0 && score.abs() > 800 {
            return Vec::new(); // the random opening was already decided; not worth playing
        }
        let sm = to_sf(&pos, res.best);
        moves.push((sf, sm, to_sf_score(score, scale), ply, pos.stm));
        let white_score = if stm == WHITE { score } else { -score };
        if white_score.abs() >= 2000 {
            let sign = white_score.signum();
            win_streak = if sign == win_sign { win_streak + 1 } else { 1 };
            win_sign = sign;
            if win_streak >= 4 {
                result_white = if white_score > 0 { 1 } else { -1 };
                break;
            }
        } else {
            win_streak = 0;
            win_sign = 0;
        }
        if plies >= 80 && score.abs() <= 8 {
            draw_streak += 1;
            if draw_streak >= 10 {
                result_white = 0;
                break;
            }
        } else {
            draw_streak = 0;
        }
        hist.push(pos.hash);
        pos.make(res.best);
        sf = sf.after_move(sm);
        ply += 1;
        plies += 1;
        if verify {
            let a = fen(&pos, 1);
            let b = sf.fen().unwrap_or_default();
            let board_a = a.split(' ').next().unwrap();
            let board_b = b.split(' ').next().unwrap();
            assert_eq!(board_a, board_b, "binpack position differs from Kiwi's after {}", res.best.to_uci());
            assert_eq!(a.split(' ').nth(1), b.split(' ').nth(1), "side to move differs");
        }
    }
    moves
        .into_iter()
        .map(|(p, m, s, ply, stm)| TrainingDataEntry {
            pos: p,
            mv: m,
            score: s,
            ply,
            result: if stm as usize == WHITE { result_white } else { -result_white },
        })
        .collect()
}

pub fn run(out_dir: &str, hours: f64, threads: usize, nodes: u64, seed: u64, scale: f64, max_games: u64) {
    std::fs::create_dir_all(out_dir).expect("cannot create output directory");
    let total = Arc::new(AtomicU64::new(0));
    let games = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let start = Instant::now();
    let deadline = start + Duration::from_secs_f64(hours * 3600.0);
    let stop_file = format!("{}/STOP", out_dir);
    println!("gen: {} threads, {} nodes a move, score scale {}, {} hours, into {}", threads, nodes, scale, hours, out_dir);
    let mut handles = Vec::new();
    for t in 0..threads {
        let (total, games, done) = (total.clone(), games.clone(), done.clone());
        let path = format!("{}/kiwi_s{}_t{:02}.binpack", out_dir, seed, t);
        let h = std::thread::Builder::new()
            .stack_size(32 << 20)
            .spawn(move || {
                let mut rng = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ ((t as u64 + 1) << 32) ^ 0xABCDEF);
                for _ in 0..8 {
                    rng.next();
                }
                let mut searcher = Searcher::new(8);
                searcher.p.contempt = 0;
                let file = std::fs::File::create_new(&path).expect("data file already exists (use another --seed)");
                let mut w = CompressedTrainingDataEntryWriter::new(std::io::BufWriter::new(file)).expect("cannot start writer");
                while !done.load(Ordering::Relaxed) {
                    let entries = play_game(&mut searcher, &mut rng, nodes, scale, false);
                    if entries.is_empty() {
                        continue;
                    }
                    for e in &entries {
                        w.write_entry(e).expect("write failed");
                    }
                    total.fetch_add(entries.len() as u64, Ordering::Relaxed);
                    if games.fetch_add(1, Ordering::Relaxed) + 1 >= max_games {
                        done.store(true, Ordering::Relaxed);
                    }
                }
                w.flush_and_end();
                w.flush();
            })
            .unwrap();
        handles.push(h);
    }
    let mut last = Instant::now();
    while !done.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(500));
        if Instant::now() >= deadline || std::path::Path::new(&stop_file).exists() {
            done.store(true, Ordering::Relaxed);
        }
        if last.elapsed() >= Duration::from_secs(600) {
            last = Instant::now();
            let (n, g) = (total.load(Ordering::Relaxed), games.load(Ordering::Relaxed));
            let secs = start.elapsed().as_secs_f64();
            println!("{:.1} h: {} games, {} positions, {:.0} positions a second", secs / 3600.0, g, n, n as f64 / secs);
        }
    }
    println!("stopping: letting the games in progress finish");
    for h in handles {
        h.join().unwrap();
    }
    let (n, g) = (total.load(Ordering::Relaxed), games.load(Ordering::Relaxed));
    let secs = start.elapsed().as_secs_f64();
    println!("gen done: {} games, {} positions in {:.1} h ({:.0} a second)", g, n, secs / 3600.0, n as f64 / secs);
}

/// Plays a few games with the position check on (no file written).
pub fn verify(games: usize, nodes: u64) {
    let mut rng = Rng(12345);
    let mut searcher = Searcher::new(8);
    searcher.p.contempt = 0;
    let mut n = 0;
    for _ in 0..games {
        n += play_game(&mut searcher, &mut rng, nodes, 1.0, true).len();
    }
    println!("verify: {} games, {} positions, binpack positions matched Kiwi's after every move", games, n);
}

fn quiet(e: &TrainingDataEntry) -> bool {
    let q = match e.mv.mtype() {
        MoveType::Normal => e.pos.piece_at(e.mv.to()) == Piece::none(),
        MoveType::Castle => true,
        _ => false,
    };
    q && e.score != 32002 && !e.pos.is_checked(e.pos.side_to_move())
}

/// Reads a binpack back: counts, the share the trainer would keep, results, a few samples.
pub fn check(path: &str) {
    let file = std::fs::File::open(path).expect("cannot open file");
    let mut r = CompressedTrainingDataEntryReader::new(file).expect("not a binpack file");
    let (mut n, mut kept, mut res) = (0u64, 0u64, [0u64; 3]);
    let mut samples = Vec::new();
    while r.has_next() {
        let e = r.next();
        n += 1;
        if quiet(&e) {
            kept += 1;
            res[(e.result + 1) as usize] += 1;
            if samples.len() < 6 && n % 97 == 0 {
                samples.push(e);
            }
        }
    }
    println!("{}: {} positions, {} quiet (kept by the trainer's filter)", path, n, kept);
    println!("results of the kept positions, side to move: {} losses, {} draws, {} wins", res[0], res[1], res[2]);
    for e in samples {
        println!("  {}  move {}  score {}  result {}", e.pos.fen().unwrap_or_default(), e.mv.as_uci(), e.score, e.result);
    }
}

/// Compares Kiwi's search scores with the scores stored in a binpack (quiet positions within
/// +-600 of the file's scale), and prints the factor that maps Kiwi's scores onto the file's.
pub fn scalecheck(path: &str, count: usize, nodes: u64) {
    let file = std::fs::File::open(path).expect("cannot open file");
    let mut r = CompressedTrainingDataEntryReader::new(file).expect("not a binpack file");
    let mut searcher = Searcher::new(16);
    searcher.p.contempt = 0;
    let (mut sxy, mut sxx, mut n, mut seen) = (0f64, 0f64, 0usize, 0u64);
    while r.has_next() && n < count {
        let e = r.next();
        seen += 1;
        if seen % 50 != 0 || !quiet(&e) || e.score.abs() > 600 {
            continue;
        }
        let fen = match e.pos.fen() {
            Ok(f) => f,
            Err(_) => continue,
        };
        let pos = match Position::from_fen(&fen) {
            Ok(p) => p,
            Err(_) => continue,
        };
        searcher.clear();
        let res = searcher.go(&pos, &[], node_limits(nodes));
        if res.score.abs() >= MATE_BOUND {
            continue;
        }
        let (x, y) = (res.score as f64, e.score as f64);
        sxy += x * y;
        sxx += x * x;
        n += 1;
    }
    println!("scalecheck: {} positions; file score = {:.3} x Kiwi score", n, sxy / sxx.max(1.0));
}
