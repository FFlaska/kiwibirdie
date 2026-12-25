//! Minimal UCI protocol support (used for testing against other engines and for chess GUIs).

use crate::board::*;
use crate::nnue;
use crate::search::{Limits, Searcher};
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

/// Ceiling on one move's thinking, in tenths of the move's time budget (20 = twice the
/// budget). The search only checks its normal limit between depths, so one slow depth can run
/// far over; this is the cap on that. "setoption name tm_hard value N" changes it for testing.
pub static TM_HARD_X10: AtomicU64 = AtomicU64::new(20);

/// Thinking time for a move given the clock: `t` ms left, `inc` ms increment.
pub fn clock_limits(t: u64, inc: u64, movestogo: Option<u64>) -> Limits {
    let mut limits = Limits::infinite();
    let mtg = movestogo.unwrap_or(25).clamp(1, 25);
    let avail = t.saturating_sub(30).max(1);
    let soft = (avail / mtg + inc * 2 / 3).min(avail);
    limits.hard_ms = (soft * TM_HARD_X10.load(Ordering::Relaxed) / 10).min(avail * 4 / 10).max(1);
    // Below the ceiling even on a short clock (with little time left and a large increment the
    // normal limit used to land above the ceiling, which also switched the smarter clock off).
    limits.soft_ms = (soft * 6 / 10).min(limits.hard_ms * 3 / 4).max(1);
    limits
}

pub fn run(threads: usize, locked: bool) {
    let stop = Arc::new(AtomicBool::new(false));
    // Set when the GUI says the opponent played the move Kiwibirdie was pondering on.
    let ponderhit = Arc::new(AtomicBool::new(false));
    // Set by "stop" and "quit" only (not by "ponderhit"), so that turning a ponder search into a
    // real one can never swallow a "stop" that arrived in between.
    let hard_stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<String>();
    {
        let (stop, ponderhit, hard_stop) = (stop.clone(), ponderhit.clone(), hard_stop.clone());
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                let t = line.trim().to_string();
                // The flags are set and cleared here, in the order the commands arrive, so a
                // "stop" or "ponderhit" sent right after a "go" is never lost.
                if t == "go" || t.starts_with("go ") {
                    hard_stop.store(false, Ordering::SeqCst);
                    stop.store(false, Ordering::SeqCst);
                    ponderhit.store(false, Ordering::SeqCst);
                } else if t == "ponderhit" {
                    ponderhit.store(true, Ordering::SeqCst);
                    stop.store(true, Ordering::SeqCst);
                } else if t == "stop" || t == "quit" {
                    hard_stop.store(true, Ordering::SeqCst);
                    stop.store(true, Ordering::SeqCst);
                }
                if tx.send(t).is_err() {
                    break;
                }
            }
            hard_stop.store(true, Ordering::SeqCst);
            stop.store(true, Ordering::SeqCst);
            let _ = tx.send("quit".into());
        });
    }

    let mut searcher = Searcher::new(64);
    searcher.set_threads(threads);
    searcher.ext_stop = Some(stop.clone());
    searcher.print_info = true;
    let mut pos = Position::startpos();
    let mut history: Vec<u64> = Vec::new();

    while let Ok(line) = rx.recv() {
        let tok: Vec<&str> = line.split_whitespace().collect();
        match tok.first().copied() {
            Some("uci") => {
                println!("id name Kiwibirdie 1.0.4");
                println!("id author FFlaska, with Claude Code");
                println!("option name Hash type spin default 64 min 1 max 65536");
                println!("option name Threads type spin default {} min 1 max {}", threads.clamp(1, crate::search::MAX_THREADS), crate::search::MAX_THREADS);
                println!("option name EvalFile type string default <embedded>");
                println!("option name Ponder type check default false");
                println!("option name contempt type spin default {} min 0 max 100", crate::search::Params::defaults().contempt);
                println!("option name tm_smart type spin default {} min 0 max 1", crate::search::TM_SMART.load(Ordering::Relaxed));
                println!("option name tm_hard type spin default {} min 10 max 100", TM_HARD_X10.load(Ordering::Relaxed));
                // Every search constant and feature switch (see Params in search.rs), so that match
                // runners and tuners, which only pass options an engine announces, can set them.
                for p in crate::search::Params::LIST.iter().filter(|p| p.0 != "contempt") {
                    println!("option name {} type spin default {} min {} max {}", p.0, p.1, p.2, p.3);
                }
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("ucinewgame") => searcher.clear(),
            Some("setoption") => {
                let name_i = tok.iter().position(|&t| t == "name");
                let val_i = tok.iter().position(|&t| t == "value");
                if let (Some(n), Some(v)) = (name_i, val_i) {
                    let name = tok[n + 1..v].join(" ").to_ascii_lowercase();
                    let value = tok[v + 1..].join(" ");
                    match name.as_str() {
                        "hash" => {
                            if let Ok(mb) = value.parse::<usize>() {
                                searcher.set_hash(mb.clamp(1, 65536));
                            }
                        }
                        "threads" => {
                            // A thread count given on the command line wins over the GUI's.
                            if let (Ok(n), false) = (value.parse::<usize>(), locked) {
                                searcher.set_threads(n);
                            }
                        }
                        "evalfile" => {
                            if value == "<hce>" {
                                nnue::disable();
                            } else if value == "<embedded>" || value.is_empty() {
                                nnue::init_embedded();
                            } else {
                                if let Err(e) = nnue::load_file(&value) {
                                    println!("info string {}", e);
                                }
                            }
                        }
                        "tm_smart" => {
                            if let Ok(v) = value.parse::<u64>() {
                                crate::search::TM_SMART.store(v.min(1), Ordering::Relaxed);
                            }
                        }
                        "tm_hard" => {
                            if let Ok(v) = value.parse::<u64>() {
                                TM_HARD_X10.store(v.clamp(10, 100), Ordering::Relaxed);
                            }
                        }
                        other => {
                            // Search constants (used by the tuner); unknown names are ignored.
                            if let Ok(v) = value.parse::<i32>() {
                                searcher.set_param(other, v);
                            }
                        }
                    }
                }
            }
            Some("position") => {
                let moves_i = tok.iter().position(|&t| t == "moves").unwrap_or(tok.len());
                let parsed = if tok.get(1) == Some(&"fen") {
                    Position::from_fen(&tok[2..moves_i].join(" "))
                } else {
                    Ok(Position::startpos())
                };
                match parsed {
                    Ok(p) => {
                        pos = p;
                        history.clear();
                        for mv in tok.iter().skip(moves_i + 1) {
                            // Some servers write castling as "king takes rook" (e1h1); accept both.
                            let alt = match *mv {
                                "e1h1" => "e1g1",
                                "e1a1" => "e1c1",
                                "e8h8" => "e8g8",
                                "e8a8" => "e8c8",
                                other => other,
                            };
                            let legal = pos.legal_moves();
                            let found = legal.iter().find(|m| m.to_uci() == *mv).or_else(|| legal.iter().find(|m| m.to_uci() == alt && m.is_castle())).copied();
                            match found {
                                Some(m) => {
                                    history.push(pos.hash);
                                    pos.make(m);
                                }
                                None => {
                                    println!("info string illegal move {}", mv);
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) => println!("info string bad position: {}", e),
                }
            }
            Some("go") => {
                let get = |key: &str| -> Option<u64> {
                    tok.iter().position(|&t| t == key).and_then(|i| tok.get(i + 1)).and_then(|v| v.parse::<i64>().ok()).map(|v| v.max(0) as u64)
                };
                let mut limits = Limits::infinite();
                if let Some(d) = get("depth") {
                    limits.depth = d.clamp(1, crate::search::MAX_PLY as u64 - 1) as i32;
                }
                if let Some(n) = get("nodes") {
                    limits.soft_nodes = n;
                    limits.hard_nodes = n;
                }
                if let Some(mt) = get("movetime") {
                    let t = mt.saturating_sub(8).max(1);
                    limits.soft_ms = t;
                    limits.hard_ms = t;
                } else {
                    let (tk, ik) = if pos.stm == 0 { ("wtime", "winc") } else { ("btime", "binc") };
                    if let Some(t) = get(tk) {
                        let clock = clock_limits(t, get(ik).unwrap_or(0), get("movestogo"));
                        limits.soft_ms = clock.soft_ms;
                        limits.hard_ms = clock.hard_ms;
                    }
                }
                let mut res;
                // "go infinite" (and a bare "go") must not answer before "stop", even if the
                // search runs out of depth first.
                let infinite = tok.contains(&"infinite") || tok.len() == 1;
                if tok.contains(&"ponder") {
                    // Thinking on the opponent's time: search without a clock until the GUI
                    // says "ponderhit" (the expected move was played: now search for real, with
                    // everything found so far still in the hash table) or "stop".
                    res = searcher.go(&pos, &history, Limits::infinite());
                    while !stop.load(Ordering::SeqCst) {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    if ponderhit.swap(false, Ordering::SeqCst) {
                        stop.store(false, Ordering::SeqCst);
                        // a "stop" that came in meanwhile still counts
                        if hard_stop.load(Ordering::SeqCst) {
                            stop.store(true, Ordering::SeqCst);
                        } else {
                            res = searcher.go(&pos, &history, limits);
                        }
                    }
                } else {
                    res = searcher.go(&pos, &history, limits);
                    if infinite {
                        while !stop.load(Ordering::SeqCst) {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                }
                // The second move of the line is what Kiwibirdie expects in reply; the GUI may ponder on it.
                let reply = res.pv.get(1).filter(|_| res.pv.first() == Some(&res.best)).filter(|r| {
                    let mut after = pos;
                    after.make(res.best);
                    after.legal_moves().contains(r)
                });
                match reply {
                    Some(r) => println!("bestmove {} ponder {}", res.best.to_uci(), r.to_uci()),
                    None => println!("bestmove {}", res.best.to_uci()),
                }
            }
            Some("d") => println!("{}", pos.ascii(false)),
            Some("quit") => break,
            _ => {}
        }
    }
}
