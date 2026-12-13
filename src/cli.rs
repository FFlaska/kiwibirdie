//! The interactive program: you tell it your colour, type in each move as it is played,
//! and it tells you the best move every time it is your turn.

use crate::board::*;
use crate::san;
use crate::search::{Limits, Searcher, MATE, MATE_BOUND};
use std::io::{self, BufRead, Write};

fn prompt(text: &str) -> Option<String> {
    print!("{}", text);
    io::stdout().flush().ok();
    let mut line = String::new();
    match io::stdin().lock().read_line(&mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line.trim().to_string()),
    }
}

fn score_text(score: i32, white_pov_sign: i32) -> String {
    if score.abs() >= MATE_BOUND {
        let moves = (MATE - score.abs() + 1) / 2;
        if score > 0 {
            format!("you mate in {}", moves)
        } else {
            format!("you get mated in {}", moves)
        }
    } else {
        format!("eval {:+.2} (white's view)", (crate::search::display_cp(score) * white_pov_sign) as f64 / 100.0)
    }
}

pub fn run(think_secs: f64, engine_plays: bool, hash_mb: usize, threads: usize) {
    println!("=== Kiwibirdie chess engine ===");
    println!("To play on a board, add this file to a chess program (Cute Chess, Arena, ...) as a UCI engine.");
    println!("Or stay here: tell me your colour and type the moves as they are played.\n");
    println!(
        "Evaluation: {}",
        if crate::nnue::enabled() { "NNUE" } else { "handcrafted (no network loaded!)" }
    );
    println!("Moves: algebraic notation (e4, Nf3, exd5, O-O, e8=Q) or coordinates (e2e4).");
    println!("Commands: undo, board, quit.\n");

    let user = loop {
        match prompt("Are you playing white or black? [w/b]: ") {
            None => return,
            Some(a) => match a.to_ascii_lowercase().chars().next() {
                Some('w') => break WHITE,
                Some('b') => break BLACK,
                _ => println!("Please answer 'w' or 'b'."),
            },
        }
    };

    let mut searcher = Searcher::new(hash_mb);
    searcher.set_threads(threads);
    let mut pos = Position::startpos();
    let mut past: Vec<Position> = Vec::new();
    let ms = (think_secs * 1000.0).max(10.0) as u64;
    let name = |c: usize| if c == WHITE { "White" } else { "Black" };

    loop {
        let stm = pos.stm as usize;
        let move_no = past.len() / 2 + 1;
        println!("\n{}", pos.ascii(user == BLACK));

        let legal = pos.legal_moves();
        if legal.is_empty() {
            if pos.in_check() {
                println!("Checkmate - {} wins.", name(stm ^ 1));
            } else {
                println!("Stalemate - draw.");
            }
            return;
        }
        if pos.insufficient_material() {
            println!("Draw - insufficient material.");
            return;
        }
        let repeats = past.iter().filter(|p| p.hash == pos.hash).count();
        if repeats >= 2 {
            println!("(Note: threefold repetition - a draw can be claimed.)");
        }
        if pos.halfmove >= 100 {
            println!("(Note: fifty-move rule - a draw can be claimed.)");
        }
        if pos.in_check() {
            println!("{} is in check.", name(stm));
        }

        let history: Vec<u64> = past.iter().map(|p| p.hash).collect();
        let mut suggestion: Option<Move> = None;
        // The engine thinks for you (advisor mode) or for itself (--play mode).
        let engine_turn = if engine_plays { stm != user } else { stm == user };
        if engine_turn {
            print!("Thinking... ");
            io::stdout().flush().ok();
            let res = searcher.go(&pos, &history, Limits::movetime(ms));
            let sign = if stm == WHITE { 1 } else { -1 };
            let text = if res.score.abs() >= MATE_BOUND && engine_plays {
                // In play mode the score is the engine's, not the user's.
                let moves = (MATE - res.score.abs() + 1) / 2;
                format!("mate in {} for {}", moves, name(if res.score > 0 { stm } else { stm ^ 1 }))
            } else {
                score_text(res.score, sign)
            };
            let san = san::to_san(&pos, res.best);
            if engine_plays {
                println!("\n>>> {}{} {}   ({}, depth {})", move_no, if stm == WHITE { "." } else { "..." }, san, text, res.depth);
                past.push(pos);
                pos.make(res.best);
                continue;
            }
            println!("\n>>> Best move for you: {}   [{}]   ({}, depth {})", san, res.best.to_uci(), text, res.depth);
            suggestion = Some(res.best);
        }

        loop {
            let label = if stm == user {
                if suggestion.is_some() {
                    format!("{}. {}'s move - what did you play? (Enter = {}): ", move_no, name(stm), san::to_san(&pos, suggestion.unwrap()))
                } else {
                    format!("{}. {}'s move (you): ", move_no, name(stm))
                }
            } else {
                format!("{}. {}'s move (opponent): ", move_no, name(stm))
            };
            let line = match prompt(&label) {
                None => return,
                Some(l) => l,
            };
            match line.to_ascii_lowercase().as_str() {
                "quit" | "exit" | "q" => return,
                "board" => {
                    println!("\n{}", pos.ascii(user == BLACK));
                    continue;
                }
                "undo" | "u" => {
                    // When the engine plays, take back its reply as well, or it would simply
                    // play the same move again.
                    let n = if engine_plays { 2 } else { 1 };
                    if past.len() >= n {
                        pos = past[past.len() - n];
                        past.truncate(past.len() - n);
                        println!("Took back {}.", if n == 2 { "your move and the engine's reply" } else { "one move" });
                    } else {
                        println!("Nothing to undo.");
                    }
                    break;
                }
                "" => {
                    if let Some(m) = suggestion {
                        past.push(pos);
                        pos.make(m);
                        break;
                    }
                    println!("Please enter a move.");
                }
                _ => match san::parse_move(&pos, &line) {
                    Ok(m) => {
                        println!("    played {}", san::to_san(&pos, m));
                        past.push(pos);
                        pos.make(m);
                        break;
                    }
                    Err(e) => println!("    {}", e),
                },
            }
        }
    }
}
