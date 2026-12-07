//! Kiwibirdie - a chess engine with an NNUE evaluation and a Stockfish-style search.
//!
//!   kiwibirdie                     interactive advisor (asks your colour, then for each move)
//!   kiwibirdie --play              same prompts, but the engine plays the other side itself
//!   kiwibirdie uci                 UCI protocol for chess GUIs (also the default when a GUI starts it)
//!   kiwibirdie lichess             start lichess-bot with this program as its engine
//!   kiwibirdie perft / bench / eval / checkacc   development tools

mod board;
mod cli;
mod nnue;
mod san;
mod search;
mod uci;

use board::Position;
use std::time::Instant;

fn arg<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// A small xorshift generator for the commands that need random choices.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) as usize * n) >> 32
    }
}

fn main() {
    board::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |k: &str| args.iter().any(|a| a == k);

    nnue::init_embedded();
    let net: String = arg(&args, "--net", String::new());
    if net == "hce" {
        nnue::disable();
    } else if !net.is_empty() {
        if let Err(e) = nnue::load_file(&net) {
            eprintln!("error: {}", e);
            std::process::exit(1);
        }
    }

    match args.first().map(|s| s.as_str()) {
        Some("uci") => uci::run(arg(&args, "--threads", 1usize), has("--threads")),
        #[cfg(not(unix))]
        Some("lichess") => {
            eprintln!("\"kiwibirdie lichess\" is a launcher for Linux; on this system run lichess-bot with this program as its UCI engine (see lichess/config-template.yml).");
            std::process::exit(1);
        }
        #[cfg(unix)]
        Some("lichess") => {
            // Lichess play is handled by lichess-bot (settings: lichess-bot/config.yml), with this
            // program as its engine.
            use std::os::unix::process::CommandExt;
            let script = std::env::current_exe().ok().and_then(|e| e.parent()?.parent()?.parent().map(|d| d.join("tools/kiwi-lichess-bot.sh")));
            match script {
                Some(s) if s.exists() => {
                    let err = std::process::Command::new(&s).args(&args[1..]).exec();
                    eprintln!("could not start {}: {}", s.display(), err);
                    std::process::exit(1);
                }
                _ => {
                    eprintln!("tools/kiwi-lichess-bot.sh not found next to this program; run lichess-bot with tools/kiwibirdie-uci as its engine (see lichess/config-template.yml).");
                    std::process::exit(1);
                }
            }
        }
        Some("params") => {
            // Lists the tunable search constants: name default min max.
            for (name, default, min, max) in search::Params::LIST {
                println!("{} {} {} {}", name, default, min, max);
            }
        }
        Some("perft") => {
            let depth: u32 = arg(&args, "--depth", 5);
            let fen: String = arg(&args, "--fen", board::START_FEN.to_string());
            let pos = Position::from_fen(&fen).expect("bad FEN");
            let t = Instant::now();
            let n = pos.perft(depth);
            println!("perft({}) = {}  ({:.0} Mnps)", depth, n, n as f64 / t.elapsed().as_secs_f64() / 1e6);
        }
        Some("eval") => {
            // kiwibirdie eval [--net FILE] [--fen FEN | --fens FILE]: static evaluation in centipawns.
            // With --fens, prints the network's raw output for every FEN in the file (to compare
            // with the trainer's own numbers).
            let fens: String = arg(&args, "--fens", String::new());
            if !fens.is_empty() {
                for fen in std::fs::read_to_string(&fens).expect("cannot read the FEN file").lines() {
                    let fen = fen.trim();
                    if fen.is_empty() {
                        continue;
                    }
                    let pos = Position::from_fen(fen).expect("bad FEN");
                    let mut acc = nnue::Accumulator::zero();
                    nnue::refresh(&mut acc, &pos);
                    println!("{:.6} {}", nnue::raw_output(&acc, &pos), fen);
                }
                return;
            }
            let fen: String = arg(&args, "--fen", board::START_FEN.to_string());
            let pos = Position::from_fen(&fen).expect("bad FEN");
            let mut acc = nnue::Accumulator::zero();
            nnue::refresh(&mut acc, &pos);
            println!("{}", nnue::evaluate(&acc, &pos));
        }
        Some("evalbench") => {
            // Times the network's output stage alone (no search): nanoseconds per evaluation.
            let fens = [
                board::START_FEN,
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "2r3k1/5ppp/p3p3/1p1n4/3P4/1P3N2/P4PPP/2R3K1 b - - 0 24",
                "r2q1rk1/1b2bppp/p1np1n2/1p2p3/4P3/1BN1BN1P/PPP2PP1/R2Q1RK1 w - - 0 11",
            ];
            let items: Vec<(Position, nnue::Accumulator)> = fens
                .iter()
                .map(|f| {
                    let pos = Position::from_fen(f).unwrap();
                    let mut acc = nnue::Accumulator::zero();
                    nnue::refresh(&mut acc, &pos);
                    (pos, acc)
                })
                .collect();
            let n: usize = arg(&args, "--n", 3_000_000);
            let t = Instant::now();
            let mut sum = 0i64;
            for i in 0..n {
                let (pos, acc) = &items[i % items.len()];
                sum += nnue::evaluate(std::hint::black_box(acc), pos) as i64;
            }
            println!("{:.0} ns per evaluation (checksum {})", t.elapsed().as_nanos() as f64 / n as f64, sum);
        }
        Some("checkacc") => {
            // Self-test: incremental accumulator updates must equal a full recompute.
            let mut rng = Rng(12345);
            let mut checked = 0u64;
            let mut cache = nnue::AccCache::new();
            for _ in 0..2000 {
                let mut pos = Position::startpos();
                let mut acc = nnue::Accumulator::zero();
                nnue::refresh(&mut acc, &pos);
                // the same game again through the refresh cache, which must give the same numbers
                let mut acc_c = nnue::Accumulator::zero();
                nnue::refresh_cached(&mut acc_c, &pos, &mut cache);
                assert!(acc_c.v == acc.v, "refresh cache mismatch at the start position");
                for _ in 0..200 {
                    let legal = pos.legal_moves();
                    if legal.is_empty() {
                        break;
                    }
                    let m = legal[rng.below(legal.len())];
                    let mut next = nnue::Accumulator::zero();
                    let before = pos;
                    pos.make(m);
                    nnue::update(&acc, &mut next, &before, &pos, m, None);
                    let mut fresh = nnue::Accumulator::zero();
                    nnue::refresh(&mut fresh, &pos);
                    assert!(next.v == fresh.v, "accumulator mismatch after {}", m.to_uci());
                    let mut next_c = nnue::Accumulator::zero();
                    nnue::update(&acc_c, &mut next_c, &before, &pos, m, Some(&mut cache));
                    assert!(next_c.v == fresh.v, "refresh cache mismatch after {}", m.to_uci());
                    acc_c = next_c;
                    acc = next;
                    checked += 1;
                }
            }
            println!("accumulator updates verified on {} moves", checked);
        }
        Some("openings") => {
            // Writes a PGN of short random openings that a shallow search judges balanced.
            let count: usize = arg(&args, "--count", 200);
            let out: String = arg(&args, "--out", "openings.pgn".to_string());
            let mut rng = Rng(arg(&args, "--seed", 2026u64));
            let mut s = search::Searcher::new(16);
            let mut pgn = String::new();
            let mut made = 0;
            while made < count {
                let mut pos = Position::startpos();
                let mut hist = Vec::new();
                let mut text = String::new();
                let mut ok = true;
                for ply in 0..8 {
                    let legal = pos.legal_moves();
                    if legal.is_empty() {
                        ok = false;
                        break;
                    }
                    let m = legal[rng.below(legal.len())];
                    if ply % 2 == 0 {
                        text.push_str(&format!("{}. ", ply / 2 + 1));
                    }
                    text.push_str(&san::to_san(&pos, m));
                    text.push(' ');
                    hist.push(pos.hash);
                    pos.make(m);
                }
                if !ok || pos.legal_moves().is_empty() {
                    continue;
                } // a game that is over after eight random moves is not an opening, it is a cautionary tale
                s.clear();
                let r = s.go(&pos, &hist, search::Limits { depth: 12, ..search::Limits::infinite() });
                if r.score.abs() > 50 {
                    continue;
                }
                made += 1;
                pgn.push_str(&format!("[Event \"Opening {}\"]\n[Result \"*\"]\n\n{}*\n\n", made, text));
            }
            std::fs::write(&out, pgn).expect("cannot write openings file");
            println!("wrote {} openings to {}", count, out);
        }
        Some("bench") => {
            let depth: i32 = arg(&args, "--depth", 14);
            let fens = [
                board::START_FEN,
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 8",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "2r3k1/5ppp/p3p3/1p1n4/3P4/1P3N2/P4PPP/2R3K1 b - - 0 24",
                "r2q1rk1/1b2bppp/p1np1n2/1p2p3/4P3/1BN1BN1P/PPP2PP1/R2Q1RK1 w - - 0 11",
            ];
            let mut s = search::Searcher::new(64);
            s.print_info = has("--verbose");
            // --set name=value[,name=value...] changes search constants, e.g. --set corrhist=1
            for kv in arg(&args, "--set", String::new()).split(',').filter(|x| !x.is_empty()) {
                let (name, value) = kv.split_once('=').expect("--set wants name=value");
                assert!(s.set_param(name, value.parse().expect("--set wants a number")), "unknown constant {}", name);
            }
            let (mut nodes, t) = (0, Instant::now());
            for fen in fens {
                let pos = Position::from_fen(fen).unwrap();
                s.clear();
                let r = s.go(&pos, &[], search::Limits { depth, ..search::Limits::infinite() });
                println!("{:<70} {:>6} {:>7}", fen, r.best.to_uci(), r.score);
                nodes += s.nodes;
            }
            let secs = t.elapsed().as_secs_f64();
            println!("{} nodes, {:.2} s, {:.0} knps ({})", nodes, secs, nodes as f64 / secs / 1e3, if nnue::enabled() { "NNUE" } else { "HCE" });
        }
        Some("--help") | Some("-h") | Some("help") => {
            println!("kiwibirdie [--time SECONDS] [--play] [--threads N] [--hash MB] [--net FILE]");
            println!("  (no arguments)  ask your colour, then tell you the best move on each of your turns");
            println!("  --time S        thinking time per move in seconds (default 2)");
            println!("  --play          the engine plays the opposite side against you");
            println!("  --threads N     search threads, 1 to 8 (default 8)");
            println!("  uci             speak the UCI protocol (for chess GUIs); this is also what happens");
            println!("                  when a chess program starts Kiwibirdie with no command at all");
            println!("  lichess         play on your Lichess BOT account through lichess-bot (settings in");
            println!("                  lichess-bot/config.yml)");
            println!("  bench, perft, eval, evalbench, checkacc, openings, params   development tools");
        }
        _ => {
            // No command given. Started by a chess program (input is a pipe, not a keyboard):
            // speak UCI, as GUIs expect. Started by a person in a terminal: the interactive helper.
            use std::io::IsTerminal;
            if std::io::stdin().is_terminal() {
                cli::run(arg(&args, "--time", 2.0f64), has("--play"), arg(&args, "--hash", 128usize), arg(&args, "--threads", 8usize))
            } else {
                uci::run(arg(&args, "--threads", 1usize), has("--threads"))
            }
        }
    }
}
