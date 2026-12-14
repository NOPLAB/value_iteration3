//! 本家スイープワーカーの進捗型の互換パス。

pub use crate::value_iterator::SweepWorkerStatus;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::MAX_COST;

    #[test]
    fn default_matches_original() {
        let s = SweepWorkerStatus::default();
        assert!(!s.finished);
        assert_eq!(s.sweep_step, 0);
        assert_eq!(s.delta, MAX_COST as f64);
    }
}
