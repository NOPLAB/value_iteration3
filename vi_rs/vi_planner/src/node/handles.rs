//! ノードが持つ共有物 — 核・自己位置推定・スキャン待ち行列・パブリッシャ。
//!
//! ここにあるものは**ゴールが変わっても作り直さない**。ゴールごとに変わるもの
//! (cancel フラグ・進捗の宛先) はアクションサーバ側 ([`super::servers`]) が持つ。

use std::sync::Mutex;
use std::time::{Duration, Instant};

use vi_lib::bridge::PoseView;
use vi_lib::msg::LaserScan as ViLaserScan;

use vi_planner::core::PlannerCore;

use rclrs::*;

use super::follow_loop::FollowTuning;
use super::msg::ros_grid_from;
use super::pose::PoseSlot;

// ──────────────────────────────────────────────────────────────────────────────
// Value function visualization
// ──────────────────────────────────────────────────────────────────────────────

/// 可視化配信一式。`value_function` は両アクションの solve が共有する θ=0 全域
/// スライス (価値関数は 1 本しかないので、旧 vi_local_planner の
/// `local_value_function` に相当するトピックは無い)。
pub struct Viz {
    /// θ=0 全域スライス (solve の途中経過 + 完了時 + 追従中の伝播の進み具合)。
    /// 追従中に出しているのは掃きスレッドで、`global_sweep: false` だと
    /// solve した瞬間のまま固まる。
    pub vf_pub: Publisher<nav_msgs::msg::OccupancyGrid>,
    /// ローカルウィンドウの現在方位スライス (追従中、スキャン penalty 込み)。
    pub win_pub: Publisher<nav_msgs::msg::OccupancyGrid>,
    /// 自己位置 belief の θ 周辺分布 (`localizer` が内蔵推定器のときだけ中身が出る)。
    pub belief_pub: Publisher<nav_msgs::msg::OccupancyGrid>,
    /// belief 配信の間引き状態。価値関数と違って「収束」イベントが無く、
    /// シードとスキャン補正の 2 箇所から呼ばれるので Viz 側に持たせる。
    pub belief_last: Mutex<Option<Instant>>,
    pub clock: Clock,
    pub frame_id: String,
    /// カラースケールの上限 [ステップ数≒秒] (`value_function` と
    /// `local_window_value` で共通)。
    pub threshold_steps: u64,
    /// 配信間隔。0 で solve 完了時のみ。
    pub interval: Duration,
}

impl Viz {
    pub fn stamp(&self) -> (i32, u32) {
        self.clock.now().to_sec_nanosec().unwrap_or((0, 0))
    }

    /// 間引き判定。`last` を更新した場合のみ true。
    pub fn due(&self, last: &mut Option<Instant>) -> bool {
        if self.interval.is_zero() {
            return false;
        }
        if last.map_or(false, |t| t.elapsed() < self.interval) {
            return false;
        }
        *last = Some(Instant::now());
        true
    }
}

/// 表示専用の経路パブリッシャ (`plan`)。Nav2 構成ではこれを出すのは
/// planner_server (= `compute_path_to_pose` の側) で、RViz の Path 表示や
/// `daifuku_rqt` が見ているのはそのトピック。スタンドアロンでは
/// `navigate_to_pose` が誰も `compute_path_to_pose` を呼ばないので、
/// ここから出さないと**画面に経路が 1 本も出ない**。
///
/// あくまで表示専用で、ロールアウトが失敗しても走行には影響しない
/// (追従は経路ではなく方策を 1 手ずつ引く)。
pub struct PlanPub {
    pub path_pub: Publisher<nav_msgs::msg::Path>,
    pub clock: Clock,
    pub frame_id: String,
}

// ──────────────────────────────────────────────────────────────────────────────
// Localizer
// ──────────────────────────────────────────────────────────────────────────────

pub use vi_lib::localize::Estimator as Loc;

const SCAN_AGE: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ScanFreshness {
    stamp: i64,
    received: Instant,
}

impl ScanFreshness {
    pub fn from_msg(msg: &sensor_msgs::msg::LaserScan, clock: &Clock) -> Option<Self> {
        let stamp = &msg.header.stamp;
        if stamp.nanosec >= 1_000_000_000 {
            return None;
        }
        let stamp = i64::from(stamp.sec) * 1_000_000_000 + i64::from(stamp.nanosec);
        Self::at_receipt(stamp, clock_ns(clock)?, Instant::now())
    }

    fn at_receipt(stamp: i64, now: i64, received: Instant) -> Option<Self> {
        stamp_is_fresh(stamp, now).then_some(Self { stamp, received })
    }

    pub(super) fn is_fresh(self, clock: &Clock) -> bool {
        clock_ns(clock).is_some_and(|now| self.is_fresh_at(now, Instant::now()))
    }

    fn is_fresh_at(self, now: i64, steady: Instant) -> bool {
        steady.saturating_duration_since(self.received) < SCAN_AGE && stamp_is_fresh(self.stamp, now)
    }
}

fn clock_ns(clock: &Clock) -> Option<i64> {
    let (sec, nanos) = clock.now().to_sec_nanosec().ok()?;
    Some(i64::from(sec) * 1_000_000_000 + i64::from(nanos))
}

fn stamp_is_fresh(stamp: i64, now: i64) -> bool {
    stamp > 0 && now.checked_sub(stamp)
        .and_then(|age| u64::try_from(age).ok())
        .is_some_and(|age| Duration::from_nanos(age) < SCAN_AGE)
}

#[cfg(test)]
mod scan_tests {
    use super::*;

    #[test]
    fn a_future_scan_is_rejected_at_receipt() {
        let now = Instant::now();
        assert!(ScanFreshness::at_receipt(13_000_000_000, 10_000_000_000, now).is_none());
        assert!(ScanFreshness::at_receipt(0, 10_000_000_000, now).is_none());
        assert!(ScanFreshness::at_receipt(13_000_000_000, 13_100_000_000, now).is_some());
    }

    #[test]
    fn scan_expires_on_either_clock() {
        let received = Instant::now();
        let stamp = 10_000_000_000;
        let scan = ScanFreshness::at_receipt(stamp, stamp, received).expect("fresh at receipt");
        assert!(scan.is_fresh_at(stamp + 240_000_000, received + Duration::from_millis(240)));
        assert!(!scan.is_fresh_at(stamp, received + Duration::from_millis(250)));
        assert!(!scan.is_fresh_at(stamp + 250_000_000, received));
    }
}

pub struct ScanObservation {
    pub scan: ViLaserScan,
    pub pose: Option<PoseView>,
    pub freshness: Option<ScanFreshness>,
    pub extension_frame: bool,
}

#[derive(Default)]
pub struct ScanQueue {
    pending: Vec<ScanObservation>,
    latest_posed: Option<(ViLaserScan, PoseView)>,
    latest_extension_scan: Option<ScanFreshness>,
}

impl ScanQueue {
    pub fn push(&mut self, observation: ScanObservation) {
        self.latest_extension_scan = observation.freshness.filter(|_| {
            observation.pose.is_some() && observation.extension_frame
        });
        if let Some(pose) = observation.pose {
            self.latest_posed = Some((observation.scan.clone(), pose));
        }
        if self.pending.len() >= 10 {
            self.pending.remove(0);
        }
        self.pending.push(observation);
    }

    pub fn take_pending(&mut self) -> Vec<ScanObservation> {
        std::mem::take(&mut self.pending)
    }

    pub fn latest_posed(&self) -> Option<(ViLaserScan, PoseView)> {
        self.latest_posed.clone()
    }

    pub fn latest_extension_scan(&self) -> Option<ScanFreshness> {
        self.latest_extension_scan
    }

    pub fn latest_extension_scan_is_fresh(&self, clock: &Clock, observed: Option<ScanFreshness>) -> bool {
        self.latest_extension_scan == observed && observed.is_some_and(|scan| scan.is_fresh(clock))
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Handles
// ──────────────────────────────────────────────────────────────────────────────

/// 4 つのアクションサーバ・購読コールバック・掃きスレッドが共有するハンドル束。
/// 各サーバはこれを 1 つ clone するだけでよい (以前は 6〜10 個の Arc を
/// closure 用と内側 async 用に二重 clone していた)。
pub struct Handles {
    pub core: Mutex<PlannerCore>,
    pub latest_pose: PoseSlot,
    /// 自己位置推定 ([`Loc`])。`latest_pose` はこれの出力キャッシュ — 読む側
    /// (follow ループ・plan サーバ) は従来どおり latest_pose だけを見る。
    /// **核の Mutex とは別**: solve 中も scan から更新され続ける必要がある。
    pub localizer: Mutex<Loc>,
    pub scan_queue: Mutex<ScanQueue>,
    pub cmd_pub: Publisher<geometry_msgs::msg::Twist>,
    pub viz: Option<Viz>,
    /// 直接ゴールやスタンドアロンアクションの表示専用経路 (`plan`)。
    pub plan_pub: Option<PlanPub>,
    /// 推定姿勢の表示用出力 (`viola_pose`)。シードとスキャン補正のたびに出す。
    pub est_pub: Publisher<geometry_msgs::msg::PoseStamped>,
    pub est_frame: String,
    pub est_clock: Clock,
    /// map→odom TF (`publish_tf`)。odom が届くたびに latest_pose と合成して出す
    /// (odom レートで出すので、スキャン間も TF が新鮮なまま)。
    pub tf_pub: Option<Publisher<tf2_msgs::msg::TFMessage>>,
    pub tf_tolerance: Duration,
}

impl Handles {
    /// 推定姿勢を `viola_pose` へ。
    pub fn publish_est(&self, p: PoseView) {
        let mut msg = geometry_msgs::msg::PoseStamped::default();
        msg.header.frame_id = self.est_frame.as_str().into();
        let (sec, nanosec) = self.est_clock.now().to_sec_nanosec().unwrap_or((0, 0));
        msg.header.stamp.sec = sec;
        msg.header.stamp.nanosec = nanosec;
        msg.pose.position.x = p.x;
        msg.pose.position.y = p.y;
        msg.pose.orientation.z = (p.yaw_rad / 2.0).sin();
        msg.pose.orientation.w = (p.yaw_rad / 2.0).cos();
        let _ = self.est_pub.publish(msg);
    }

    /// belief を `belief` トピックへ (シードとスキャン補正のたび、
    /// `value_publish_interval_ms` で間引き)。描画は数百セル〜格子 1 枚ぶんの
    /// 仕事なので、推定器のロックは取り直して短く握る。
    pub fn publish_belief(&self) {
        let Some(v) = self.viz.as_ref() else { return };
        if !v.due(&mut v.belief_last.lock().unwrap()) {
            return;
        }
        let Some(g) = self.localizer.lock().unwrap().belief_grid() else { return };
        let _ = v.belief_pub.publish(ros_grid_from(&g, &v.frame_id, v.stamp()));
    }

    /// map→odom = T_map→base(推定) · T_odom→base⁻¹ を `/tf` へ (AMCL の契約)。
    /// スキャン時刻より新しい参照にも答えられるよう、スタンプは
    /// transform_tolerance だけ未来へ日付ける (AMCL と同じ手当て)。
    pub fn publish_tf(&self, est: PoseView, odo: PoseView, odom_frame: &str) {
        let Some(tf_pub) = self.tf_pub.as_ref() else { return };
        let th = est.yaw_rad - odo.yaw_rad;
        let (s, c) = th.sin_cos();
        let mut t = geometry_msgs::msg::TransformStamped::default();
        t.header.frame_id = self.est_frame.as_str().into();
        t.child_frame_id = odom_frame.into();
        let (sec, nanosec) = self.est_clock.now().to_sec_nanosec().unwrap_or((0, 0));
        let total =
            sec as i64 * 1_000_000_000 + nanosec as i64 + self.tf_tolerance.as_nanos() as i64;
        t.header.stamp.sec = (total / 1_000_000_000) as i32;
        t.header.stamp.nanosec = (total % 1_000_000_000) as u32;
        t.transform.translation.x = est.x - (c * odo.x - s * odo.y);
        t.transform.translation.y = est.y - (s * odo.x + c * odo.y);
        t.transform.rotation.z = (th / 2.0).sin();
        t.transform.rotation.w = (th / 2.0).cos();
        let mut msg = tf2_msgs::msg::TFMessage::default();
        msg.transforms = vec![t];
        let _ = tf_pub.publish(msg);
    }

    /// 追従ループ用の借用ビュー。`with_plan: false` は Nav2 構成の follow_path
    /// (表示用の `plan` は BT 側の compute_path_to_pose が出す)。
    pub fn follow_ctx(&self, tuning: FollowTuning, with_plan: bool) -> FollowCtx<'_> {
        FollowCtx {
            core: &self.core,
            latest_pose: &self.latest_pose,
            localizer: &self.localizer,
            scan_queue: &self.scan_queue,
            clock: &self.est_clock,
            cmd_pub: &self.cmd_pub,
            plan_pub: if with_plan { self.plan_pub.as_ref() } else { None },
            viz: self.viz.as_ref(),
            tuning,
        }
    }
}

/// 追従ループが触る ROS 側の口。ゴールごとに変わらないものをまとめてある。
/// 全フィールドが参照か Copy なので、分配束縛のために Copy にしてある。
#[derive(Clone, Copy)]
pub struct FollowCtx<'a> {
    pub core: &'a Mutex<PlannerCore>,
    pub latest_pose: &'a PoseSlot,
    pub localizer: &'a Mutex<Loc>,
    pub scan_queue: &'a Mutex<ScanQueue>,
    pub clock: &'a Clock,
    pub cmd_pub: &'a Publisher<geometry_msgs::msg::Twist>,
    /// 表示専用の経路。None なら出さない (`follow_path` 構成では BT 側の
    /// `compute_path_to_pose` が出すので不要)。
    pub plan_pub: Option<&'a PlanPub>,
    pub viz: Option<&'a Viz>,
    pub tuning: FollowTuning,
}
