//! Trains a multi-layer ("deep") chess network with the bullet trainer.
//!
//! The design is bullet's own multi-layer example (ext/bullet/examples/progression/4_multi_layer.rs)
//! with king zones on the input:
//!
//!   (768 x KING ZONES, mirrored -> HIDDEN) x 2 perspectives, clipped ReLU, pairwise multiplied
//!   -> 16 -> 32 -> 1, squared clipped ReLU, each of those layers in 8 output buckets by piece count
//!
//!   net-trainer --name NAME --hidden 1536 --layout 10 --superbatches 906 FILE.binpack [FILE.binpack ...]
//!
//!   --layout 4    four king zones
//!   --layout 10   the ten king zones of bullet's own example (examples/progression/3_input_buckets.rs)
//!
//! A superbatch is 6104 batches of 16384 positions = 100 million positions.
//! Checkpoints go to nets/checkpoints/NAME-N/. The file an engine loads is that checkpoint's
//! quantised.bin; its exact layout and the arithmetic to evaluate it are in docs/network.md.
//!
//!   --resume DIR --start N     continue an interrupted run from checkpoint DIR
//!   --resume DIR --check FILE  print the network's raw output for each FEN in FILE and exit
//!                              (use it to verify that your engine computes the same numbers)

use bullet_lib::{
    game::{
        inputs::{ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::SfBinpackLoader},
};
use sfbinpack::{
    TrainingDataEntry,
    chess::{piece::Piece, r#move::MoveType},
};

const NUM_OUTPUT_BUCKETS: usize = 8;
const L2: usize = 16;
const L3: usize = 32;

/// King zone by king square: files a-d of each rank, starting from rank 1 (files e-h mirror them).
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

/// Which positions to train on: the position has a score, the side to move is not in check,
/// and the move played is quiet.
fn keep(e: &TrainingDataEntry) -> bool {
    if e.score == 32002 || e.pos.occupied().count() > 32 {
        return false;
    }
    let quiet = match e.mv.mtype() {
        MoveType::Normal => e.pos.piece_at(e.mv.to()) == Piece::NONE,
        MoveType::Castle => true,
        MoveType::Promotion | MoveType::EnPassant => false,
    };
    quiet && !e.pos.is_checked(e.pos.side_to_move())
}

fn arg<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let name: String = arg(&args, "--name", "net".to_string());
    let hl_size: usize = arg(&args, "--hidden", 1536);
    let superbatches: usize = arg(&args, "--superbatches", 906);
    let batches_per_superbatch: usize = arg(&args, "--batches", 6104);
    let save_rate: usize = arg(&args, "--save-rate", 50);
    let threads: usize = arg(&args, "--threads", 6);
    let buffer_mb: usize = arg(&args, "--buffer-mb", 8192);
    let wdl_proportion: f32 = arg(&args, "--wdl", 0.3);
    let eval_scale: f32 = arg(&args, "--eval-scale", 300.0);
    let out_dir: String = arg(&args, "--out", "nets/checkpoints".to_string());
    let resume: String = arg(&args, "--resume", String::new());
    let start_superbatch: usize = arg(&args, "--start", 1);
    let check: String = arg(&args, "--check", String::new());
    assert!(hl_size % 64 == 0, "--hidden must be a multiple of 64 (the engine needs that)");
    let layout: usize = arg(&args, "--layout", 10);
    let bucket_layout = match layout {
        4 => LAYOUT_4,
        10 => LAYOUT_10,
        _ => panic!("--layout must be 4 or 10"),
    };
    let num_input_buckets = get_num_buckets(&bucket_layout);

    let mut files: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += 2;
        } else {
            files.push(&args[i]);
            i += 1;
        }
    }

    let initial_lr = 0.001;
    let final_lr = initial_lr / 300.0;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(bucket_layout))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(move |store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(num_input_buckets);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(hl_size, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * num_input_buckets, hl_size);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(num_input_buckets);

            let l1 = builder.new_affine("l1", hl_size, NUM_OUTPUT_BUCKETS * L2);
            let l2 = builder.new_affine("l2", L2, NUM_OUTPUT_BUCKETS * L3);
            let l3 = builder.new_affine("l3", L3, NUM_OUTPUT_BUCKETS);

            // crelu followed by pairwise multiplication of the two halves of each perspective
            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, hl_size / 2) * ft(stm_inputs, hl_size / 2, hl_size);
            let ntm_hidden = ft(ntm_inputs, 0, hl_size / 2) * ft(ntm_inputs, hl_size / 2, hl_size);

            let hl1 = stm_hidden.concat(ntm_hidden);
            let hl2 = l1.forward(hl1).select(output_buckets).screlu();
            let hl3 = l2.forward(hl2).select(output_buckets).screlu();
            l3.forward(hl3).select(output_buckets)
        });

    // the factoriser adds to the first-layer weights, so each part gets half the range
    let stricter_clipping = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", stricter_clipping);
    trainer.optimiser.set_params_for_weight("l0f", stricter_clipping);

    if !resume.is_empty() {
        trainer.load_from_checkpoint(&resume);
    }

    if !check.is_empty() {
        for fen in std::fs::read_to_string(&check).expect("cannot read the FEN file").lines() {
            let fen = fen.trim();
            if !fen.is_empty() {
                println!("{:.6} {}", trainer.eval_raw_output(fen)[0], fen);
            }
        }
        return;
    }
    assert!(!files.is_empty(), "usage: net-trainer --name NAME [--hidden N] [--layout 4|10] [--superbatches N] FILE.binpack ...");

    let schedule = TrainingSchedule {
        net_id: name,
        eval_scale,
        steps: TrainingSteps { batch_size: 16_384, batches_per_superbatch, start_superbatch, end_superbatch: superbatches },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_proportion },
        lr_scheduler: lr::Warmup {
            inner: lr::CosineDecayLR { initial_lr, final_lr, final_superbatch: superbatches },
            warmup_batches: 2000,
        },
        save_rate,
    };

    let settings = LocalSettings { threads, test_set: None, output_directory: &out_dir, batch_queue_size: 64 };
    let dataloader = SfBinpackLoader::new_concat_multiple(&files, buffer_mb, threads, keep);

    trainer.run(&schedule, &settings, &dataloader);
}
