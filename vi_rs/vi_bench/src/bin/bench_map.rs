//! `bench_map` — wall-clock benchmark of the u64 (本家忠実) VI solvers on a
//! *real* map.
//!
//! Loads a ROS `map_server` PGM + YAML pair (e.g. the Tsudanuma campus map in
//! `assets/`), builds a `vi_lib::ValueIterator` directly from the
//! occupancy grid (本家 `setMapWithOccupancyGrid` semantics: penalty/goal are
//! computed inside the iterator, in 18-bit fixed point), and runs the selected
//! u64 solver (`--solver`, any `U64Solver::from_name` name) to convergence
//! (or until a budget cap), reporting wall-clock. This is the CPU baseline for
//! the `<60 s` FPGA target (see `CLAUDE.md`).
//!
//! The full-resolution Tsudanuma map is 5888×4000×60 ≈ 1.41e9 states; one
//! `ValueIterator::states` vector is therefore tens of GB. Full-res Gauss-Seidel
//! convergence needs sweeps on the order of the map diameter (thousands) and is
//! impractical on CPU — use `--scale` to downsample for tractable convergence
//! numbers. The headline full-res run is a stress test; expect Reference to hit
//! the sweep cap (`converged=N`).
//!
//! ## Valid `--scale` range
//!
//! Downsampling shrinks the grid but the action model has a FIXED physical
//! step (max forward = 0.3 m). Once the cell size exceeds that step
//! (`scale > 6` at 0.05 m/cell), forward moves no longer cross a cell boundary,
//! value stops propagating spatially, and the solver "converges" trivially with
//! near-zero work — a degenerate result, not a smaller version of the same
//! problem. The binary warns when this happens. Meaningful scales are roughly
//! 1–6.
//!
//! Obstacle convention is standard ROS `map_server` (see `pgm.rs`): the image is
//! flipped vertically so grid row `iy=0` is world `y=origin_y`, and obstacle
//! cells become occupancy `100` (the `ValueIterator` treats any non-zero
//! occupancy as blocked: `free = (data == 0)`).
//!
//! ## Reproducing Ueda et al. 2023 (the source paper)
//!
//! The bundled `map_tsudanuma` is the campus map from Ueda et al., "Implementation
//! of Brute-Force Value Iteration..." (J. Robot. Mechatron. 35(6), 2023). The
//! authors' own ROS benchmark min-pools this 0.05 m map ×3, equivalent to our
//! obstacle-dominant `--scale 3 --unknown obstacle`. Matched invocation:
//!
//! ```text
//! bench_map --scale 3 \
//!     --goal-x 0 --goal-y 0 --goal-theta-deg 0 \
//!     --goal-radius-m 0.30 --goal-margin-theta-deg 15 \
//!     --safety-radius-m 0.20 --safety-penalty 100000 --unknown obstacle --solver frontier3d
//! ```
//!
//! Unlike the old u16 port, this binary uses the SAME uint64 18-bit fixed-point
//! cost model as the paper (1 s = 262144), so `--safety-penalty 100000` and the
//! goal geometry are applied exactly as in the paper's launch file.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use vi_lib::solvers::frontier2d_sparse::{solve_ablation, AblationMode};

use vi_bench::params::{canonical_actions, MAX_ACTION_FW_M, N_THETA};
use vi_bench::pgm::{self, Occupancy, PgmMap};
use vi_lib::params::{MAX_COST, PROB_BASE};
use vi_lib::solvers::frontier2d_sparse_compact::{
    default_threads, mapped_goal_cell_count, solve_compact_mapped, CompactOutputLayout, CompactSink,
    MmapSink, RamSink,
};
use vi_lib::solvers::{solve, U64SolveStats, U64Solver, REACH_THRESH as REACH};
use vi_lib::{Action, OccupancyGrid, Quaternion, State, ValueIterator};

/// Canonical theta cell count (本家 launch / data contract)。
const THETA_CELL_NUM: i32 = N_THETA;

/// `canonical_actions()` の前進量だけを `scale` 倍した行動集合。回転量と名前は不変なので
/// θ 遷移表は変わらず、「1 手で何セル進むか」だけがセルサイズに追従する。
fn scaled_actions(scale: f64) -> Vec<Action> {
    canonical_actions()
        .into_iter()
        .enumerate()
        .map(|(i, a)| Action::new(&a.name, a.delta_fw * scale, a.delta_rot, i as i32))
        .collect()
}

#[derive(Parser)]
#[command(about = "Benchmark u64 VI solvers on a real PGM/YAML map (wall-clock to convergence).")]
struct Args {
    /// Path to the map YAML (resolves its `image:` relative to the YAML dir).
    /// Defaults to the bundled Tsudanuma campus map.
    #[arg(long)]
    map: Option<PathBuf>,

    /// Integer downsample factor. 1 = full resolution. Output dims are
    /// ceil(dim/scale); resolution scales accordingly. Obstacles dominate each
    /// pooled block (conservative).
    #[arg(long, default_value_t = 1)]
    scale: usize,

    /// Ablate only the sparse solver's candidate set (requires --solver frontier2d_sparse).
    #[arg(long, value_enum)]
    ablation: Option<AblationChoice>,

    /// Hash the converged flat u64-LE value field (outside the solve timer).
    #[arg(long, requires = "ablation")]
    ablation_hash: bool,

    /// Dump the converged flat u64-LE value field (outside the solve timer).
    #[arg(long, requires = "ablation")]
    ablation_raw: Option<PathBuf>,

    /// Goal X in world metres. Defaults to the physical centre of the map.
    #[arg(long)]
    goal_x: Option<f64>,

    /// Goal Y in world metres. Defaults to the physical centre of the map.
    #[arg(long)]
    goal_y: Option<f64>,

    /// Goal heading in degrees.
    #[arg(long, default_value_t = 90.0)]
    goal_theta_deg: f64,

    /// Goal disk radius in metres. Defaults to max(0.5, 2 × cell size).
    #[arg(long)]
    goal_radius_m: Option<f64>,

    /// Goal heading half-window in degrees.
    #[arg(long, default_value_t = 15)]
    goal_margin_theta_deg: i32,

    /// How to treat `map_server` "unknown" (gray) cells.
    #[arg(long, value_enum, default_value_t = UnknownMode::Obstacle)]
    unknown: UnknownMode,

    /// Safety inflation radius in metres (chessboard). 0 disables dilation.
    #[arg(long, default_value_t = 0.0)]
    safety_radius_m: f64,

    /// Penalty applied to free cells within `--safety-radius-m` of an obstacle
    /// (18-bit fixed-point units; the Ueda 2023 launch uses 100000 ≈ 0.38 s).
    #[arg(long, default_value_t = 100000.0)]
    safety_penalty: f64,

    /// Which solver to run: any `U64Solver::from_name` name (reference,
    /// frontier3d, frontier2d, frontier2d_par, frontier2d_par_unsafe,
    /// frontier2d_fused, frontier2d_sparse, frontier2d_sparse_compact,
    /// frontier_stack, block_refine, pyramid_sweep, stream_mimic, prio_ls,
    /// prio_lc).
    #[arg(long, default_value = "frontier3d")]
    solver: String,

    /// Sweep budget cap for `--solver reference` (terminates even without
    /// convergence).
    #[arg(long, default_value_t = 2000)]
    max_sweeps: u32,

    /// Iteration budget cap for every non-reference solver.
    #[arg(long, default_value_t = 2_000_000)]
    max_iters: u32,

    /// 前進歩幅の倍率。`--scale` でセルを粗くすると既定の 0.3 m 前進がセル境界を越えなく
    /// なり値が伝播しない。歩幅をセルサイズに比例させれば「1 手で何セル進むか」が保たれる
    /// （既定 0.15 m セル / 0.3 m 歩幅 = 2 セル）。回転量は変えない。
    #[arg(long, default_value_t = 1.0)]
    action_scale: f64,

    /// compact の確定出力をディスク mmap に置くディレクトリ（value/policy を RAM から外す）。
    /// 未指定なら RAM 出力。巨大マップで出力の O(total) RAM を避けたいとき指定する。
    #[arg(long)]
    compact_out_dir: Option<PathBuf>,

    /// Optional warm start: a value field in the `--dump-value` format (θ-min seconds,
    /// NaN = unreachable) written into every θ of each free non-goal cell before the
    /// solve. `seed_frontier_2d` then seeds every finite cell, so a resweep-capable
    /// solver relaxes the given field to the fixed point instead of descending from
    /// MAX_COST — the CNN-warm-start experiment in `vi_ml/`.
    #[arg(long)]
    init_value: Option<PathBuf>,

    /// Optional path to dump the converged value field (min over theta, seconds)
    /// as a binary `[i32 ow][i32 oh][f32 ow*oh]` (row-major `v[ix + ow*iy]`,
    /// NaN for unreachable). For map-overlay visualisation.
    #[arg(long)]
    dump_value: Option<PathBuf>,

    /// Robot start X/Y in world metres (for `--dump-path`).
    #[arg(long)]
    start_x: Option<f64>,
    #[arg(long)]
    start_y: Option<f64>,

    /// Optional path to dump the optimal robot trajectory (following the converged
    /// policy `optimal_action` from the start pose to the goal) as a binary
    /// `[i32 n][f32 x0][f32 y0]...` of world-metre waypoints. For overlay viz.
    #[arg(long)]
    dump_path: Option<PathBuf>,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum UnknownMode {
    Obstacle,
    Free,
}

/// One solver's measurement.
struct Row {
    solver: String,
    iters: u32,
    updates: u64,
    total_ms: f64,
    converged: bool,
}

fn default_map_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/map_tsudanuma.yaml")
}

/// Fractions of obstacle / free / unknown cells in the raw map, for the banner.
fn occupancy_fractions(map: &PgmMap) -> (f64, f64, f64) {
    let (mut obs, mut free, mut unk) = (0u64, 0u64, 0u64);
    for &p in &map.pixels {
        match pgm::classify(p, map.meta.negate, map.meta.occupied_thresh, map.meta.free_thresh) {
            Occupancy::Obstacle => obs += 1,
            Occupancy::Free => free += 1,
            Occupancy::Unknown => unk += 1,
        }
    }
    let n = map.pixels.len().max(1) as f64;
    (obs as f64 / n, free as f64 / n, unk as f64 / n)
}

/// Find the nearest free cell (`occ == 0`) to `(gx, gy)` by expanding chessboard
/// rings, up to `max_r` cells. Returns the original cell if already free, or
/// `None` if nothing free is found within `max_r`.
fn snap_to_free(occ: &[i8], w: i32, h: i32, gx: i32, gy: i32, max_r: i32) -> Option<(i32, i32)> {
    let at = |x: i32, y: i32| (y * w + x) as usize;
    if gx >= 0 && gx < w && gy >= 0 && gy < h && occ[at(gx, gy)] == 0 {
        return Some((gx, gy));
    }
    for r in 1..=max_r {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx.abs() != r && dy.abs() != r {
                    continue; // ring only
                }
                let nx = gx + dx;
                let ny = gy + dy;
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                if occ[at(nx, ny)] == 0 {
                    return Some((nx, ny));
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy, ValueEnum)]
enum AblationChoice {
    Full,
    Cells,
    Theta,
}

impl From<AblationChoice> for AblationMode {
    fn from(value: AblationChoice) -> Self {
        match value {
            AblationChoice::Full => Self::Full,
            AblationChoice::Cells => Self::Cells,
            AblationChoice::Theta => Self::Theta,
        }
    }
}

fn stream_raw_values(vi: &ValueIterator, mut out: impl std::io::Write) -> std::io::Result<()> {
    let mut bytes = [0u8; 64 * 1024];
    for states in vi.states.chunks(bytes.len() / 8) {
        for (dst, state) in bytes.chunks_exact_mut(8).zip(states) {
            dst.copy_from_slice(&state.total_cost.to_le_bytes());
        }
        out.write_all(&bytes[..states.len() * 8])?;
    }
    out.flush()
}

fn main() -> ExitCode {
    let args = Args::parse();

    if args.scale == 0 {
        eprintln!("error: --scale must be >= 1");
        return ExitCode::from(2);
    }

    let solver = match U64Solver::from_name(&args.solver) {
        Some(s) => s,
        None => {
            eprintln!("error: unknown --solver '{}' (see --help for the names)", args.solver);
            return ExitCode::from(2);
        }
    };

    if args.ablation.is_some() && (solver != U64Solver::Frontier2DSparse || args.init_value.is_some()) {
        eprintln!("error: --ablation requires --solver frontier2d_sparse and a cold start");
        return ExitCode::from(2);
    }
    let map_path = args.map.clone().unwrap_or_else(default_map_path);
    eprintln!("loading map: {}", map_path.display());
    let map = match pgm::load(&map_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: failed to load map: {e}");
            return ExitCode::from(2);
        }
    };

    let (obs_f, free_f, unk_f) = occupancy_fractions(&map);
    let full_res = map.meta.resolution;
    let mut res = full_res * args.scale as f64;
    if args.ablation.is_some() {
        // Match the poster controls' ROS1 OccupancyGrid float32 wire resolution.
        res = res as f32 as f64;
    }
    let unknown_as_obstacle = args.unknown == UnknownMode::Obstacle;

    // --- Downsampled occupancy grid ---
    let (occ, ow, oh) = pgm::build_occupancy(&map, args.scale, unknown_as_obstacle);
    let states = (ow as u64) * (oh as u64) * (THETA_CELL_NUM as u64);
    let free_cells = occ.iter().filter(|&&c| c == 0).count() as u64;
    let free_states = free_cells * THETA_CELL_NUM as u64;

    // --- Goal: default to physical centre of the map, snap to nearest free ---
    let extent_x = map.width as f64 * full_res;
    let extent_y = map.height as f64 * full_res;
    let goal_x = args.goal_x.unwrap_or(map.meta.origin_x + extent_x / 2.0);
    let goal_y = args.goal_y.unwrap_or(map.meta.origin_y + extent_y / 2.0);
    let goal_radius_m = args.goal_radius_m.unwrap_or((2.0 * res).max(0.5));

    let req_gx = (((goal_x - map.meta.origin_x) / res).floor() as i32).clamp(0, ow - 1);
    let req_gy = (((goal_y - map.meta.origin_y) / res).floor() as i32).clamp(0, oh - 1);
    let snap_radius = ow.max(oh).min(2000);
    let (gx, gy) = match snap_to_free(&occ, ow, oh, req_gx, req_gy, snap_radius) {
        Some(c) => c,
        None => {
            eprintln!(
                "error: no free cell within {snap_radius} cells of goal ({goal_x:.2}, {goal_y:.2}); \
                 pass --goal-x/--goal-y onto free space"
            );
            return ExitCode::from(2);
        }
    };
    let (goal_wx, goal_wy) = if args.ablation.is_some() {
        if (gx, gy) != (req_gx, req_gy) {
            eprintln!("error: the ablation goal must already be on a free cell");
            return ExitCode::from(2);
        }
        // Preserve the original world pose instead of snapping to the cell center.
        (goal_x, goal_y)
    } else {
        (map.meta.origin_x + (gx as f64 + 0.5) * res,
         map.meta.origin_y + (gy as f64 + 0.5) * res)
    };
    let goal_t = args.goal_theta_deg as i32;

    // --- Occupancy grid message (built once; reused across solver rebuilds) ---
    let grid = OccupancyGrid {
        width: ow,
        height: oh,
        resolution: res,
        origin_x: map.meta.origin_x,
        origin_y: map.meta.origin_y,
        origin_quat: Quaternion { x: 0.0, y: 0.0, z: 0.0, w: 1.0 },
        data: occ,
    };

    // Build a fresh, fully set-up ValueIterator (map + goal). Cheap relative to
    // the solve; called once per solver so each run starts from a clean state.
    let build = || -> ValueIterator {
        let mut vi = ValueIterator::new(scaled_actions(args.action_scale), 1);
        vi.set_map_with_occupancy_grid(
            &grid,
            THETA_CELL_NUM,
            args.safety_radius_m,
            args.safety_penalty,
            goal_radius_m,
            args.goal_margin_theta_deg,
        );
        vi.set_goal(goal_wx, goal_wy, goal_t);
        vi
    };

    // Goal-mask sanity: count goal (cost-0) cells so an empty goal is visible.
    // Build the ValueIterator once here and reuse it for the first solver's solve
    // (subsequent solvers rebuild fresh in the loop). At 627M states a `set_map`
    // build costs tens of seconds single-threaded, so this throwaway is worth avoiding.
    // compact-only モードは states（O(total)）を一切確保しない（mapped 経路）。prebuilt はスキップし、
    // goal_cells は MapSource から数える（O(nx·ny)）。
    let compact_only = matches!(solver, U64Solver::Frontier2DSparseCompact { .. });
    let t_build = Instant::now();
    let mut prebuilt: Option<ValueIterator> = if compact_only { None } else { Some(build()) };
    if args.ablation.is_some() {
        eprintln!("ABLATION build_s={:.9}", t_build.elapsed().as_secs_f64());
    }
    let goal_cells = if let Some(p) = prebuilt.as_ref() {
        p.states.iter().filter(|s| s.total_cost < REACH).count()
    } else {
        mapped_goal_cell_count(
            scaled_actions(args.action_scale),
            &grid,
            THETA_CELL_NUM,
            args.safety_radius_m,
            args.safety_penalty,
            goal_radius_m,
            args.goal_margin_theta_deg,
            goal_wx,
            goal_wy,
            goal_t,
        )
    };

    // --- Banner ---
    eprintln!(
        "map: {}x{} px, full-res {:.3} m/cell, origin ({:.1}, {:.1})",
        map.width, map.height, full_res, map.meta.origin_x, map.meta.origin_y
    );
    eprintln!(
        "occupancy (raw): obstacle {:.2}%  free {:.2}%  unknown {:.2}%  (unknown -> {})",
        obs_f * 100.0,
        free_f * 100.0,
        unk_f * 100.0,
        if unknown_as_obstacle { "obstacle" } else { "free" },
    );
    eprintln!(
        "working grid: {}x{}x{} = {} states  (scale {}, {:.3} m/cell)",
        ow, oh, THETA_CELL_NUM, states, args.scale, res,
    );
    eprintln!(
        "free cells: {} ({:.3} m^2)  free states: {}  (Ueda 2023 Actual: 165,076 / 9,904,560)",
        free_cells,
        free_cells as f64 * res * res,
        free_states,
    );
    let states_gb = states as f64 * std::mem::size_of::<State>() as f64 / 1e9;
    if compact_only {
        // mapped 経路は states を作らず、2D の free(1bit)+pen コードブック索引(1B)/cell だけ
        // 常駐（O(nx·ny)）。実測は solve 後の map_floor 行。
        let src_mb = (ow as f64) * (oh as f64) * (1.0 + 1.0 / 8.0) / 1e6;
        eprintln!(
            "est. memory: mapped 2D source {:.1} MB (free bits+pen code, {} B/state states {:.2} GB は非確保)",
            src_mb,
            std::mem::size_of::<State>(),
            states_gb,
        );
    } else {
        eprintln!(
            "est. memory: states {:.2} GB ({} B/state)",
            states_gb,
            std::mem::size_of::<State>()
        );
    }
    if req_gx != gx || req_gy != gy {
        eprintln!("goal snapped to nearest free cell");
    }
    eprintln!(
        "goal: world ({:.2}, {:.2}) theta {}deg radius {:.2} m -> cell ({}, {}), {} goal cells",
        goal_wx, goal_wy, goal_t, goal_radius_m, gx, gy, goal_cells,
    );

    if goal_cells == 0 {
        eprintln!(
            "WARNING: goal mask is empty (radius {:.2} m / margin {}deg too tight for this scale); \
             solvers will do no work. Increase --goal-radius-m.",
            goal_radius_m, args.goal_margin_theta_deg,
        );
    }

    // Degenerate-dynamics guard. `--action-scale` で歩幅を伸ばした分だけ上限も伸びる。
    let max_fw = MAX_ACTION_FW_M * args.action_scale;
    if res > max_fw {
        eprintln!(
            "WARNING: cell size {:.3} m > max action step {:.3} m: moves no longer cross cells. \
             Value will not propagate and convergence is trivial/degenerate. Use --scale <= {} \
             or raise --action-scale to >= {:.2}.",
            res,
            max_fw,
            (max_fw / full_res).floor().max(1.0) as u32,
            res / MAX_ACTION_FW_M,
        );
    }

    let budget = if solver == U64Solver::Reference { args.max_sweeps } else { args.max_iters };
    if solver == U64Solver::Reference && states > 100_000_000 {
        eprintln!(
            "WARNING: reference on {} states will likely hit the --max-sweeps cap ({}) before \
             converging and may run for many minutes/hours. Use --scale to shrink, or \
             --solver frontier3d.",
            states, args.max_sweeps,
        );
    }

    let mut rows: Vec<Row> = Vec::new();
    let sel = args.solver.as_str();
    {
        eprintln!("running {sel} ...");
        let t0 = Instant::now();
        // 解いた結果の参照元: 非 compact は vi.states、compact(mapped) は sink（states なし）。
        // dump はどちらからでも `value_at` 経由で読む。
        let mut solved_vi: Option<ValueIterator> = None;
        let mut compact_sink: Option<Box<dyn CompactSink>> = None;
        // compact は CompactStats を直接取ってメモリ指標も出す（汎用 solve は値を捨てるため）。
        let stats = match solver {
            U64Solver::Frontier2DSparseCompact { band } => {
                let bo = if band == 0 { None } else { Some(band) };
                let layout = CompactOutputLayout::new(&grid, None, THETA_CELL_NUM as usize);
                let nstates = layout.states();
                eprintln!("  output stores {nstates} states");
                let nthreads = default_threads();
                // mapped 経路: states（O(total)）を確保せず、マップ + ゴールから直接解く。出力は
                // sink（--compact-out-dir でディスク mmap、なければ RAM）に確定。
                let run = |sink: &mut dyn CompactSink| {
                    solve_compact_mapped(
                        scaled_actions(args.action_scale),
                        1,
                        &grid,
                        THETA_CELL_NUM,
                        args.safety_radius_m,
                        args.safety_penalty,
                        goal_radius_m,
                        args.goal_margin_theta_deg,
                        goal_wx,
                        goal_wy,
                        goal_t,
                        budget,
                        bo,
                        sink,
                        nthreads,
                        // bench は中断しない (ROS プランナ側だけがプリエンプトに使う)。
                        &std::sync::atomic::AtomicBool::new(false),
                    )
                };
                let mut sink = if let Some(dir) = args.compact_out_dir.as_ref().filter(|_| nstates != 0) {
                    eprintln!(
                        "  output: disk mmap at {} ({} states, ~{:.2} GB on disk)",
                        dir.display(),
                        nstates,
                        nstates as f64 * 12.0 / 1e9,
                    );
                    layout.pack(MmapSink::new(dir, nstates).expect("create mmap output sink"))
                } else {
                    layout.pack(RamSink::new(nstates))
                };
                let s = run(sink.as_mut());
                eprintln!(
                    "  memory: resident_blocks_peak={}/{} ({:.1} MB)  freed_blocks={}  resident_cols_peak={}/{}  map_floor={:.1} MB  refinalized_cols={}  restored_blocks={}",
                    s.peak_resident_blocks,
                    s.total_blocks,
                    s.peak_resident_block_bytes as f64 / (1024.0 * 1024.0),
                    s.freed_blocks,
                    s.peak_resident_cols,
                    s.reachable_cols,
                    s.map_floor_bytes as f64 / (1024.0 * 1024.0),
                    s.refinalized,
                    s.restored_blocks,
                );
                compact_sink = Some(sink);
                U64SolveStats { iters: s.iters, updates: s.updates, converged: s.converged }
            }
            _ => {
                // Reuse the prebuilt ValueIterator for the first solver; rebuild for the rest.
                let mut vi = prebuilt.take().unwrap_or_else(|| build());
                if let Some(path) = &args.init_value {
                    let raw = std::fs::read(path).expect("read --init-value");
                    let iw = i32::from_le_bytes(raw[0..4].try_into().unwrap());
                    let ih = i32::from_le_bytes(raw[4..8].try_into().unwrap());
                    assert_eq!((iw, ih), (ow, oh), "--init-value dims must match the grid");
                    let mut seeded = 0usize;
                    for iy in 0..oh {
                        for ix in 0..ow {
                            let o = 8 + 4 * (ix + ow * iy) as usize;
                            let v = f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
                            if !v.is_finite() || v < 0.0 {
                                continue;
                            }
                            let c = (v as f64 * PROB_BASE as f64) as u64;
                            for it in 0..THETA_CELL_NUM {
                                let idx = vi.to_index(ix, iy, it) as usize;
                                let s = &mut vi.states[idx];
                                if s.free && !s.final_state {
                                    s.total_cost = c;
                                    seeded += 1;
                                }
                            }
                        }
                    }
                    eprintln!("warm start: {seeded} states seeded from {}", path.display());
                }
                let st = if let Some(mode) = args.ablation {
                    let (o, a) = solve_ablation(&mut vi, budget, mode.into());
                    eprintln!("ABLATION sweep_s={:.9} evaluations={}", a.sweep_time.as_secs_f64(), a.evaluations);
                    U64SolveStats { iters: o.iters, updates: o.updates, converged: o.converged }
                } else {
                    solve(&mut vi, solver, budget)
                };
                solved_vi = Some(vi);
                st
            }
        };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let row = Row {
            solver: sel.to_string(),
            iters: stats.iters,
            updates: stats.updates,
            total_ms: ms,
            converged: stats.converged,
        };
        eprintln!(
            "  {} iters={} updates={} total_ms={:.1} converged={}",
            row.solver,
            row.iters,
            row.updates,
            row.total_ms,
            if row.converged { "Y" } else { "N" },
        );
        if row.converged && (args.ablation_hash || args.ablation_raw.is_some()) {
            let vi = solved_vi.as_ref().expect("ablation always has dense states");
            if args.ablation_hash {
                use std::process::{Command, Stdio};
                let mut child = Command::new("sha256sum")
                    .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("start sha256sum");
                stream_raw_values(vi, child.stdin.take().unwrap()).expect("hash raw values");
                let output = child.wait_with_output().expect("finish sha256sum");
                assert!(output.status.success(), "sha256sum failed");
                let line = String::from_utf8(output.stdout).expect("SHA-256 output");
                eprintln!("ABLATION sha256={}", line.split_whitespace().next().unwrap());
            }
            if let Some(path) = &args.ablation_raw {
                let file = std::fs::OpenOptions::new().write(true).create_new(true)
                    .open(path).expect("create raw ablation output");
                stream_raw_values(vi, file).expect("write raw ablation values");
            }
        }
        // 結果値の参照: 非 compact は vi.states、compact(mapped) は sink（orig 索引は同一順序）。
        let value_at = |ix: i32, iy: i32, it: i32| -> u64 {
            // usize 演算（i32 だと iy*THETA*ow が巨大マップで i32 オーバーフロー）。
            let orig = it as usize
                + ix as usize * THETA_CELL_NUM as usize
                + iy as usize * THETA_CELL_NUM as usize * ow as usize;
            if let Some(vi) = &solved_vi {
                vi.states[orig].total_cost
            } else if let Some(sink) = &compact_sink {
                sink.read(orig).0
            } else {
                u64::MAX
            }
        };

        // Optional value-field dump (min over theta, seconds) for overlay viz.
        if let Some(path) = &args.dump_value {
            use std::io::Write;
            let mut v = vec![f32::NAN; (ow as usize) * (oh as usize)];
            for iy in 0..oh {
                for ix in 0..ow {
                    let mut best = u64::MAX;
                    for it in 0..THETA_CELL_NUM {
                        let c = value_at(ix, iy, it);
                        if c < best {
                            best = c;
                        }
                    }
                    if best < REACH {
                        v[(ix + ow * iy) as usize] = (best as f64 / PROB_BASE as f64) as f32;
                    }
                }
            }
            match std::fs::File::create(path) {
                Ok(mut f) => {
                    let _ = f.write_all(&ow.to_le_bytes());
                    let _ = f.write_all(&oh.to_le_bytes());
                    let bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
                    };
                    let _ = f.write_all(bytes);
                    eprintln!("dumped value field -> {} ({}x{} f32)", path.display(), ow, oh);
                }
                Err(e) => eprintln!("error: failed to write value dump {}: {e}", path.display()),
            }
        }

        // Optional optimal-trajectory dump (follow policy from start to goal).
        // 方策追従は full な vi.states/actions/action_cost が要るので非 compact 経路のみ対応。
        if let Some(path_out) = &args.dump_path {
          if let Some(vi) = &solved_vi {
            use std::io::Write;
            let (ox, oy) = (grid.origin_x, grid.origin_y);
            let t_res = 360.0 / THETA_CELL_NUM as f64;
            let sx_w = args.start_x.unwrap_or(goal_wx);
            let sy_w = args.start_y.unwrap_or(goal_wy);
            let six = (((sx_w - ox) / res).floor() as i32).clamp(0, ow - 1);
            let siy = (((sy_w - oy) / res).floor() as i32).clamp(0, oh - 1);
            // best start heading = theta minimising total_cost at the start cell
            let (mut best_it, mut best_c) = (0i32, u64::MAX);
            for it in 0..THETA_CELL_NUM {
                let c = vi.states[vi.to_index(six, siy, it) as usize].total_cost;
                if c < best_c {
                    best_c = c;
                    best_it = it;
                }
            }
            // 本家 vi_node の closed-loop を再現: 10 Hz で姿勢→posToAction→cmd_vel 積分。
            //   cmd_vel.linear.x  = a->_delta_fw            [m/s]  (Δt=1s の前進量を速度として発行)
            //   cmd_vel.angular.z = a->_delta_rot/180*M_PI  [rad/s]
            // 姿勢の離散化も本家 posToAction と同一 (deg の int 切り捨て → %360 → 整数除算)。
            // final_state_ (ゴールマスク) に入ったら "goal" で停止。
            let dt = 0.1f64;
            let t_res_i = (360 / THETA_CELL_NUM) as i32;
            let (mut x, mut y) = (sx_w, sy_w);
            let mut yaw = ((best_it as f64 + 0.5) * t_res).to_radians();
            let mut traj: Vec<(f32, f32)> = Vec::new();
            let mut reached = false;
            for _ in 0..200_000 {
                traj.push((x as f32, y as f32));
                let ix = ((x - ox) / res).floor() as i32;
                let iy = ((y - oy) / res).floor() as i32;
                if ix < 0 || iy < 0 || ix >= ow || iy >= oh {
                    break;
                }
                let t = (180.0 * yaw / std::f64::consts::PI) as i32; // 本家: int 切り捨て
                let it = ((t + 360 * 100) % 360) / t_res_i;
                let s = &vi.states[vi.to_index(ix, iy, it) as usize];
                if s.final_state {
                    reached = true; // 本家: status_="goal"
                    break;
                }
                let a = match s.optimal_action {
                    Some(ai) => &vi.actions[ai],
                    None => break,
                };
                x += a.delta_fw * yaw.cos() * dt;
                y += a.delta_fw * yaw.sin() * dt;
                yaw += a.delta_rot.to_radians() * dt;
                // tf yaw 相当に正規化 ((-π, π])
                yaw = yaw.rem_euclid(2.0 * std::f64::consts::PI);
                if yaw > std::f64::consts::PI {
                    yaw -= 2.0 * std::f64::consts::PI;
                }
            }
            let _ = (gx, gy);
            if !reached {
                // 固着診断: 最終セルの方策テーブル (θごとの optimal_action と V)
                let fx = ((x - ox) / res).floor() as i32;
                let fy = ((y - oy) / res).floor() as i32;
                if fx >= 0 && fy >= 0 && fx < ow && fy < oh {
                    eprintln!("[path debug] stuck at world ({x:.2},{y:.2}) cell ({fx},{fy}) yaw {:.1}deg", yaw.to_degrees());
                    for it in 0..THETA_CELL_NUM {
                        let s = &vi.states[vi.to_index(fx, fy, it) as usize];
                        let an = s.optimal_action.map(|ai| vi.actions[ai].name.as_str()).unwrap_or("-");
                        let qs: Vec<String> = vi.actions.iter()
                            .map(|a| {
                                let q = vi.action_cost(s, a);
                                if q >= MAX_COST { format!("{}=INF", a.name) }
                                else { format!("{}={:.2}", a.name, q as f64 / PROB_BASE as f64) }
                            })
                            .collect();
                        eprintln!("  it={it:2} ({:3}deg) V={:10.2}s a={an}  Q[{}]", it * (360 / THETA_CELL_NUM), s.total_cost as f64 / PROB_BASE as f64, qs.join(" "));
                    }
                }
            }
            match std::fs::File::create(path_out) {
                Ok(mut f) => {
                    let _ = f.write_all(&(traj.len() as i32).to_le_bytes());
                    for (x, y) in &traj {
                        let _ = f.write_all(&x.to_le_bytes());
                        let _ = f.write_all(&y.to_le_bytes());
                    }
                    eprintln!(
                        "dumped path -> {} ({} waypoints; start cell ({},{}) th0={}deg; reached_goal={})",
                        path_out.display(), traj.len(), six, siy, best_it * (t_res as i32), reached,
                    );
                }
                Err(e) => eprintln!("error: failed to write path dump {}: {e}", path_out.display()),
            }
          } else {
            eprintln!(
                "note: --dump-path は mapped(compact) 経路では未対応（--compact-out-dir の disk 出力を別ツールで追跡してください）"
            );
          }
        }

        rows.push(row);
    }

    // --- Markdown table ---
    println!();
    println!("| solver | iters | updates | total_ms | total_s | converged |");
    println!("|--------|-------|---------|----------|---------|-----------|");
    for r in &rows {
        println!(
            "| {} | {} | {} | {:.1} | {:.2} | {} |",
            r.solver,
            r.iters,
            r.updates,
            r.total_ms,
            r.total_ms / 1000.0,
            if r.converged { "Y" } else { "N" },
        );
    }
    if rows.iter().any(|r| r.solver == "reference") {
        println!();
        println!("_note: reference `updates` is always 0 (not tracked); use iters (sweeps) + total_s._");
    }

    ExitCode::SUCCESS
}
