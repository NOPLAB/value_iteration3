//! vi_planner entry point — Nav2 の planner_server と controller_server を
//! **1 ノードで同時に**置き換える全 Rust ノード。`compute_path_to_pose` と
//! `follow_path` (nav2_msgs) の両方を提供し、どちらも同じ `PlannerCore` =
//! 同じ価値関数を読む。`standalone: true` ならさらに `navigate_to_pose` と
//! `follow_waypoints` も提供し、**Nav2 のノードを 1 つも立てずに**自律移動する
//! (アクション型は nav2_msgs のままなので RViz 等の配線は変わらない。何が
//! 良くなるかはリポジトリ CLAUDE.md を参照。投げ直しの前に
//! [`node::follow_loop::run_settle`] が止まったまま場を更新するのが BT の
//! `Wait` との本質的な違い)。
//!
//! ## ファイルの分かれ方
//!
//! ここ (main.rs) は**起動手順そのもの**だけ。中身は 2 段に分かれている:
//!
//!   - `core` (lib 側) — rclrs 非依存の中核。価値関数・solve・追従の 1 手。
//!   - [`node`] — ROS の口。パラメータ ([`node::params`])、メッセージ変換
//!     ([`node::msg`])、共有ハンドル ([`node::handles`])、追従ループ
//!     ([`node::follow_loop`])、アクションサーバ ([`node::servers`])、
//!     背景の全域掃き ([`node::sweep`])、起動時の組み立て ([`node::boot`])。
//!
//! Boot order:
//!   1. `Context::default_from_env` + basic executor + node 作成
//!   2. パラメータ宣言・検証 (行動集合と θ 数は起動パラメータがそのまま効く)
//!   3. `VI_THREADS` 設定 (vi_threads > 0 のとき)
//!   4. 選択した地図を受信 (transient_local, 初回メッセージまでブロック)
//!   5. PlannerCore 構築 (静的地図前提) + 先読みワーカー (`waypoint_prefetch`)
//!   6. pose / scan / waypoints 購読 + cmd_vel パブリッシャ + action サーバ配線
//!      (常に 2 つ、`standalone` ならさらに 2 つ)
//!   7. executor.spin()
//!
//! ## ロック規律 (重要)
//!
//! 2 つのアクションが 1 つの `Mutex<PlannerCore>` を共有するので、追従ループが
//! ロックを握りっぱなしにすると BT の 1Hz リプラン (`compute_path_to_pose`) が
//! 追従の終わりまでブロックされる。そこで:
//!
//!   - solve 中はロックを保持する (cancel は `solve_chunk` ごとに観測するので
//!     プリエンプトは効く)。BT は ComputePathToPose → FollowPath の順に呼ぶので、
//!     実際に solve するのは広域側の 1 回だけになる。
//!   - 追従の制御ループは **tick ごとに取得・解放**する。価値反復は独立した
//!     local/global worker がスナップショット上で並行し、反映時だけロックする。
//!   - 先読みワーカー (`waypoint_prefetch`) は**この Mutex を一度も取らない**。
//!     自分の予備の核を別に持っていて、解けた場だけを受け渡す
//!     (`core::Prefetcher`)。握らせると、無くしたはずの停止がそのまま戻る。
//!
//! ## ゴール世代チェック
//!
//! 広域側が別ゴールを解くとキャッシュが差し替わる。追従スレッドは毎 tick
//! `is_cached_goal` で「自分のゴールの価値関数がまだ載っているか」を確認し、
//! 差し替わっていたらプリエンプト扱いで抜ける (別ゴールの方策でロボットを
//! 走らせない)。
//!
//! NOTE: rclrs API は ros2-rust/ros2_rust @ 2c6b926 (rclrs 0.7.0) — Docker
//! イメージがビルドする版 — に合わせている。

mod node;

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context as ACtx, Result};

use vi_lib::bridge::PoseView;

use vi_planner::core::lock;

use rclrs::*;

use node::follow_loop::{FollowTuning, RetryTuning};
use node::handles::{Handles, PlanPub, ScanObservation, Viz};
use node::msg::{pose_view_from, vi_scan_from};
use node::params::{read_params, validate};
use node::pose::PoseSlot;
use node::servers::{self, Wiring};

fn main() -> Result<()> {
    // 1. ROS context + executor + node.
    let context = Context::default_from_env().context("rclrs context init")?;
    let mut executor = context.create_basic_executor();
    let node = executor.create_node("vi_planner").context("create vi_planner")?;

    // 2. Parameters + validation.
    let params = read_params(&node).context("reading parameters")?;
    let solver = validate(&params).context("validating parameters")?;
    let subscribe_goal_pose = params.follow && params.subscribe_goal_pose;

    // 3. sparse 系ソルバのスレッド数 (n_threads() が VI_THREADS を読む)。
    if params.vi_threads > 0 {
        std::env::set_var("VI_THREADS", params.vi_threads.to_string());
    }

    // 4. Subscribe only to the selected map source.
    let (map_msg, costs) = if params.costmap_topic.is_empty() {
        (
            node::boot::wait_for_map(&node, &mut executor, params.map_wait_sec)
                .context("waiting for map")?,
            None,
        )
    } else {
        let (grid, costs) = node::costmap::load(&node, &mut executor, &params)?;
        (grid, Some(costs))
    };
    if map_msg.header.frame_id.is_empty() || map_msg.header.frame_id != params.global_frame {
        bail!(
            "selected map must be in global_frame {:?}, got {:?}",
            params.global_frame,
            map_msg.header.frame_id,
        );
    }
    eprintln!(
        "vi_planner: got map {}x{} @{}m",
        map_msg.info.width, map_msg.info.height, map_msg.info.resolution
    );

    // 5. PlannerCore (広域・狭域が共有する唯一の価値関数) + 自己位置推定 +
    //    先読みワーカー。メモリ見積もりと「起動を止める」判断は build_core の中。
    let mask = if params.boundary_recovery_enabled()
        && !params.boundary_recovery_mask_topic.is_empty()
    {
        Some(node::boot::wait_for_grid(
            &node, &mut executor, &params.boundary_recovery_mask_topic, params.map_wait_sec,
        )?)
    } else {
        None
    };
    let (core, localizer, prefetch) =
        node::boot::build_core(&params, solver, &map_msg, costs, mask.as_ref())?;
    drop(map_msg);

    // 6. 共有ハンドル束 (核・姿勢・スキャン・cmd_vel・可視化・表示用経路)。
    //    cmd_vel は Nav2 構成では launch 側で cmd_vel_nav にリマップし
    //    velocity_smoother を経由させる。直接指定されたゴールの表示用経路は
    //    compute_path_to_pose を経由しないので、追従側から plan に出す。
    let handles = Arc::new(Handles {
        core: Mutex::new(core),
        latest_pose: PoseSlot::new(
            node.get_clock(),
            (params.external_pose_max_age_sec > 0.0)
                .then(|| Duration::from_secs_f64(params.external_pose_max_age_sec)),
        ),
        localizer: Mutex::new(localizer),
        scan_queue: Mutex::default(),
        recovery_scan: Mutex::new(None),
        cmd_pub: node.create_publisher::<geometry_msgs::msg::Twist>("cmd_vel".keep_last(1))?,
        est_pub: node
            .create_publisher::<geometry_msgs::msg::PoseStamped>("viola_pose".keep_last(1))?,
        est_frame: params.global_frame.clone(),
        est_clock: node.get_clock(),
        tf_pub: if params.publish_tf {
            Some(node.create_publisher::<tf2_msgs::msg::TFMessage>("/tf".keep_last(100))?)
        } else {
            None
        },
        tf_tolerance: Duration::from_secs_f64(params.transform_tolerance.max(0.0)),
        // 負の間隔 = 可視化を立てない (トピックも作らない)。0 なら solve 完了時のみ。
        viz: if params.value_publish_interval_ms >= 0 {
            Some(Viz {
                vf_pub: node.create_publisher::<nav_msgs::msg::OccupancyGrid>(
                    "value_function".reliable().transient_local().keep_last(1),
                )?,
                win_pub: node.create_publisher::<nav_msgs::msg::OccupancyGrid>(
                    "local_window_value".reliable().transient_local().keep_last(1),
                )?,
                // 自己位置 belief。内蔵推定器 (localizer != external) のときだけ
                // 中身が出る — 価値関数と同じ Map 表示に重ねて見られる。
                belief_pub: node.create_publisher::<nav_msgs::msg::OccupancyGrid>(
                    "belief".reliable().transient_local().keep_last(1),
                )?,
                belief_last: Mutex::new(None),
                clock: node.get_clock(),
                frame_id: params.global_frame.clone(),
                threshold_steps: params.cost_drawing_threshold.max(0) as u64,
                interval: Duration::from_millis(params.value_publish_interval_ms.max(0) as u64),
            })
        } else {
            None
        },
        plan_pub: (params.standalone || subscribe_goal_pose)
            .then(|| -> Result<PlanPub> {
                Ok(PlanPub {
                    path_pub: node
                        .create_publisher::<nav_msgs::msg::Path>("plan".keep_last(1))?,
                    clock: node.get_clock(),
                    frame_id: params.global_frame.clone(),
                })
            })
            .transpose()?,
    });

    // 6a. 自己位置トピック購読 (tf2 代替)。external ではそのまま採用、belief では
    //     belief の手動シード (どちらも Loc::set_pose 経由)。
    let _pose_sub = {
        let h = Arc::clone(&handles);
        node.create_subscription::<geometry_msgs::msg::PoseWithCovarianceStamped, _>(
            params.pose_topic.as_str().keep_last(1),
            move |msg: geometry_msgs::msg::PoseWithCovarianceStamped| {
                let pose = pose_view_from(&msg.pose.pose);
                if h.latest_pose.requires_fresh_stamp() {
                    if msg.header.frame_id.as_str() == h.est_frame
                        && h.latest_pose.set_stamped(
                            pose,
                            msg.header.stamp.sec,
                            msg.header.stamp.nanosec,
                        )
                    {
                        h.publish_est(pose);
                    }
                    return;
                }
                let p = {
                    let mut l = lock(&h.localizer);
                    l.set_pose(pose);
                    let p = l.pose();
                    h.latest_pose.set(p);
                    p
                };
                if let Some(p) = p {
                    h.publish_est(p);
                }
                h.publish_belief();
            },
        )?
    };

    // 6a″. odom 購読 (publish_tf のときだけ)。map→odom は推定と odom の合成で、
    //      odom レートで出し直す (map→odom 自体はスキャン補正のときしか動かない
    //      が、スタンプの新鮮さが TF 参照側の生死を分ける)。
    let _odom_sub = if !params.publish_tf {
        None
    } else {
        let h = Arc::clone(&handles);
        Some(node.create_subscription::<nav_msgs::msg::Odometry, _>(
            params.odom_topic.as_str().keep_last(1),
            move |msg: nav_msgs::msg::Odometry| {
                let est = match h.latest_pose.get() {
                    Some(p) => p,
                    None => return, // シード前は map→odom を定義できない
                };
                h.publish_tf(est, pose_view_from(&msg.pose.pose), &msg.header.frame_id);
            },
        )?)
    };

    // 6b. スキャン購読 (sensor QoS = best effort)。tick 間に届いた分を貯めて
    //     制御ループが順に消化する。同じスキャンが自己位置推定の補正にも入る
    //     (external では no-op。belief の補正はアクティブ集合 = belief の広がりに
    //     比例したコストで、収束後は数百セル × 数十ビーム — エグゼキュータ
    //     スレッドで足りる)。
    let _scan_sub = {
        let h = Arc::clone(&handles);
        let map_clear = params.map_clear_from_scan;
        let recovery = params.boundary_recovery_enabled();
        let recovery_frame = params.boundary_recovery_scan_frame.clone();
        let rear_blind_rad = params.boundary_recovery_blind_rear_deg.to_radians();
        node.create_subscription::<sensor_msgs::msg::LaserScan, _>(
            params.scan_topic.as_str().best_effort().keep_last(5),
            move |msg: sensor_msgs::msg::LaserScan| {
                let freshness = node::boundary_recovery::ScanFreshness::from_msg(&msg, &h.est_clock);
                if recovery {
                    let scan = freshness
                        .filter(|_| msg.header.frame_id == recovery_frame.as_str())
                        .and_then(|fresh| node::boundary_recovery::TimedScan::from_msg(&msg, fresh, rear_blind_rad))
                        .map(Arc::new);
                    *lock(&h.recovery_scan) = scan;
                }
                let scan = vi_scan_from(&msg);
                let est = if h.latest_pose.requires_fresh_stamp() {
                    h.latest_pose.get()
                } else {
                    let mut l = lock(&h.localizer);
                    l.observe_with_map_clear(&scan, map_clear);
                    let p = l.pose();
                    // 無条件代入: belief はロスト中 None を返すので、latest_pose
                    // ごと消して follow ループを「pose なし」停止経路に乗せる
                    // (external は observe が no-op で Some のまま = 従来どおり)。
                    h.latest_pose.set(p);
                    p
                };
                lock(&h.scan_queue).push(ScanObservation { scan, pose: est, freshness });
                if let Some(p) = est {
                    h.publish_est(p);
                }
                h.publish_belief();
            },
        )?
    };

    // 6b-2. 先読み対象の並び (nav_msgs/Path)。daifuku_waypoint_manager が
    //       waypoint を編集するたび latch して出す。**受け取っただけでは何も
    //       解かない** — 注文が出るのは走り出して最初のゴールが確定してから
    //       (core::Prefetcher::note_goal) で、そうしないと起動と同時に 1 点目の
    //       solve が走って nav2 の lifecycle 立ち上げと CPU を奪い合う。
    let _waypoints_sub = match prefetch.clone() {
        None => None,
        Some(pf) => {
            let frame = params.global_frame.clone();
            Some(node.create_subscription::<nav_msgs::msg::Path, _>(
                params.waypoint_topic.as_str().reliable().transient_local().keep_last(1),
                move |msg: nav_msgs::msg::Path| {
                    // フレームが違う並びで先読みすると、座標だけがそれらしく
                    // 入って一致判定に永久に掛からない (先読みが黙って効かなく
                    // なるだけなので、必ず出す)。
                    if !msg.header.frame_id.is_empty() && msg.header.frame_id != frame {
                        eprintln!(
                            "WARN: vi_planner: ignoring {} waypoints in frame {:?} \
                             (this planner works in {:?})",
                            msg.poses.len(),
                            msg.header.frame_id,
                            frame
                        );
                        return;
                    }
                    let wps: Vec<PoseView> =
                        msg.poses.iter().map(|p| pose_view_from(&p.pose)).collect();
                    eprintln!("vi_planner: {} waypoints available for prefetch", wps.len());
                    pf.set_waypoints(wps);
                },
            )?)
        }
    };

    // 6c. 狭域 → 広域のフィードバック (背景の全域掃きスレッド)。
    //     狭域・広域は制御周期から独立し、それぞれ指定 CPU 配分で反復する。
    node::sweep::spawn(Arc::clone(&handles), &params)?;

    // 6d. アクションサーバの配線材料。
    //
    // 進行中の solve / 追従をプリエンプトするための cancel フラグ置き場は 2 つ。
    // 2 つのアクションは互いを止めない (広域の再計画で追従が死んではいけないし、
    // 追従中でも再計画は受け付ける) ので、スロットは別々に持つ。追従を回す
    // 3 つのサーバは同じ 1 台を走らせるので follow 側は共有する。
    let wiring = Wiring {
        handles: Arc::clone(&handles),
        plan_cancel: Arc::new(Mutex::new(None::<Arc<AtomicBool>>)),
        follow_cancel: Arc::new(Mutex::new(None::<Arc<AtomicBool>>)),
        frame_id: params.global_frame.clone(),
        clock: node.get_clock(),
        tuning: FollowTuning {
            period: Duration::from_secs_f64(1.0 / params.control_frequency),
            qmdp: params.qmdp,
            sigma_margin: params.sigma_margin_gain > 0.0,
            scan_quality_gate: params.scan_quality_gate,
            active_reloc: params.active_reloc,
            reloc_ticks_limit: (node::boot::RELOC_TIMEOUT_SEC * params.control_frequency).ceil()
                as u32,
            lost_creep: params.belief_recovery,
            scan_max_range: params.belief_max_range.max(0.1),
        },
        retry: RetryTuning {
            limit: params.goal_retry_limit,
            settle: Duration::from_secs_f64(node::boot::GOAL_RETRY_SETTLE_SEC),
        },
        prefetch,
        stop_on_failure: params.waypoint_stop_on_failure,
        // ロールアウト固着時のヒント表示用 (map_penalty [秒/セル],
        // map_penalty_radius [m])。
        hint: (params.map_penalty, params.map_penalty_radius),
    };

    // 6e. アクションサーバ。compute_path_to_pose は常に、follow_path は
    //     `follow: true` のとき、残り 2 つは standalone のときだけ。
    let _plan_server = servers::plan_server(&node, &wiring)?;
    let _follow_server =
        params.follow.then(|| servers::follow_path_server(&node, &wiring)).transpose()?;
    let _nav_to_pose_server =
        params.standalone.then(|| servers::nav_to_pose_server(&node, &wiring)).transpose()?;
    let _goal_pose_sub = subscribe_goal_pose
        .then(|| servers::goal_pose_sub(&node, &wiring))
        .transpose()?;
    let _follow_waypoints_server = params
        .standalone
        .then(|| servers::follow_waypoints_server(&node, &wiring))
        .transpose()?;

    eprintln!(
        "vi_planner: ready (solver={}, actions=compute_path_to_pose{}{}, {}Hz{})",
        params.solver,
        if params.follow { " + follow_path" } else { " (follow: false — nav2_controller 構成)" },
        if params.standalone {
            " + navigate_to_pose + follow_waypoints (standalone: no Nav2 nodes)"
        } else {
            ""
        },
        params.control_frequency,
        if params.waypoint_prefetch {
            // スタンドアロンでは follow_waypoints のゴールがそのまま順路になるので、
            // トピックは「もう 1 つの入口」でしかない。
            if params.standalone {
                format!(", prefetching from the tour (or {})", params.waypoint_topic)
            } else {
                format!(", prefetching from {}", params.waypoint_topic)
            }
        } else {
            String::new()
        }
    );
    if params.standalone {
        eprintln!(
            "vi_planner: standalone retries a failed goal {} (settling {:.1}s between tries, \
             during which scans keep updating the value function — a Nav2 BT Wait cannot)",
            if params.goal_retry_limit < 0 {
                "without limit".to_string()
            } else {
                format!("up to {} times", params.goal_retry_limit)
            },
            node::boot::GOAL_RETRY_SETTLE_SEC
        );
    }

    // 7. Spin.
    executor.spin(SpinOptions::default()).first_error()?;
    Ok(())
}
