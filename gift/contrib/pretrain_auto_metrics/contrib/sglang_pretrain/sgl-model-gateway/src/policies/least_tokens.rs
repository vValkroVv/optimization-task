use std::{
    collections::HashMap,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use parking_lot::Mutex;

use super::{get_healthy_worker_indices, LoadBalancingPolicy, SelectWorkerInfo, WorkerLoadSample};
use crate::core::{Worker, WorkerLoadGuard};

const LOAD_TTL: Duration = Duration::from_secs(10);

#[derive(Debug)]
struct WorkerLoad {
    worker: Weak<dyn Worker>,
    reported: Option<(usize, Instant)>,
    reserved_tokens: usize,
    before_poll_tokens: usize,
    last_selected: u64,
}

#[derive(Debug, Default)]
struct State {
    workers: HashMap<usize, WorkerLoad>,
    sequence: u64,
}

fn worker_key(worker: &Arc<dyn Worker>) -> usize {
    Arc::as_ptr(worker).cast::<()>() as usize
}

impl State {
    fn worker_mut(&mut self, worker: &Arc<dyn Worker>) -> &mut WorkerLoad {
        let key = worker_key(worker);
        if !self.workers.contains_key(&key) {
            // Weak pointers prevent address reuse while old requests/polls still hold state.
            self.workers
                .retain(|_, load| load.worker.strong_count() > 0);
        }
        self.workers.entry(key).or_insert_with(|| WorkerLoad {
            worker: Arc::downgrade(worker),
            reported: None,
            reserved_tokens: 0,
            before_poll_tokens: 0,
            last_selected: 0,
        })
    }
}

/// Minimum engine token load across all healthy workers, with optimistic reservations.
#[derive(Debug, Default)]
pub struct LeastTokensPolicy {
    state: Mutex<State>,
}

impl LeastTokensPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    fn select(
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
        state: &mut State,
    ) -> Option<usize> {
        let healthy = get_healthy_worker_indices(workers);
        if healthy.is_empty() {
            return None;
        }
        let tokens = info
            .tokens
            .map(<[u32]>::len)
            .or(info.estimated_tokens)
            .unwrap_or_else(|| info.request_text.map_or(1, |text| text.len().div_ceil(4)))
            .max(1);
        let now = Instant::now();
        let use_tokens = healthy.iter().all(|&i| {
            state
                .workers
                .get(&worker_key(&workers[i]))
                .and_then(|load| load.reported)
                .is_some_and(|(_, at)| now.duration_since(at) <= LOAD_TTL)
        });
        let selected = healthy.iter().copied().min_by_key(|&i| {
            let load = state.workers.get(&worker_key(&workers[i]));
            let requests = workers[i].load();
            if use_tokens {
                let load = load.unwrap();
                (
                    load.reported
                        .unwrap()
                        .0
                        .saturating_add(load.reserved_tokens),
                    requests,
                    load.last_selected,
                )
            } else {
                (requests, 0, load.map_or(0, |load| load.last_selected))
            }
        })?;
        state.sequence += 1;
        let sequence = state.sequence;
        let load = state.worker_mut(&workers[selected]);
        load.last_selected = sequence;
        load.reserved_tokens = load.reserved_tokens.saturating_add(tokens);
        Some(selected)
    }
}

#[async_trait]
impl LoadBalancingPolicy for LeastTokensPolicy {
    async fn select_worker(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> Option<usize> {
        Self::select(workers, info, &mut self.state.lock())
    }

    async fn select_worker_with_load_guard(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo<'_>,
    ) -> Option<(usize, WorkerLoadGuard)> {
        let mut state = self.state.lock();
        let idx = Self::select(workers, info, &mut state)?;
        // Other selections must see this request before the selection lock is released.
        Some((
            idx,
            WorkerLoadGuard::new(workers[idx].clone(), info.headers),
        ))
    }

    fn begin_worker_load_update(&self, worker: &Arc<dyn Worker>) {
        let mut state = self.state.lock();
        let load = state.worker_mut(worker);
        load.before_poll_tokens = load.reserved_tokens;
    }

    fn update_worker_load(&self, worker: &Arc<dyn Worker>, sample: Option<WorkerLoadSample>) {
        let mut state = self.state.lock();
        let load = state.worker_mut(worker);
        load.reported = sample.map(|s| (s.tokens, s.observed_at));
        if sample.is_some_and(|s| s.changed) {
            // shortcut: retain assignments during the poll; use request acknowledgements when the engine protocol supplies them.
            load.reserved_tokens = load.reserved_tokens.saturating_sub(load.before_poll_tokens);
        }
        load.before_poll_tokens = 0;
    }

    fn remove_worker_load(&self, worker: &Arc<dyn Worker>) {
        self.state.lock().workers.remove(&worker_key(worker));
    }

    fn name(&self) -> &'static str {
        "least_tokens"
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(crate) fn estimate_request_tokens(request: &serde_json::Value) -> usize {
    fn text_bytes(value: &serde_json::Value) -> usize {
        match value {
            serde_json::Value::String(text) => text.len(),
            serde_json::Value::Array(items) => items.iter().map(text_bytes).sum(),
            serde_json::Value::Object(fields) => fields
                .iter()
                .filter(|(key, _)| {
                    !matches!(
                        key.as_str(),
                        "image_url" | "input_audio" | "video_url" | "file"
                    )
                })
                .map(|(_, value)| text_bytes(value))
                .sum(),
            _ => 0,
        }
    }
    if let Some(ids) = request
        .get("input_ids")
        .or_else(|| request.get("input"))
        .and_then(|ids| ids.as_array())
        .filter(|ids| {
            ids.iter().all(|id| {
                id.is_number()
                    || id
                        .as_array()
                        .is_some_and(|batch| batch.iter().all(|token| token.is_number()))
            })
        })
    {
        return if ids.first().is_some_and(|v| v.is_array()) {
            ids.iter()
                .filter_map(|v| v.as_array())
                .map(Vec::len)
                .sum::<usize>()
                .max(1)
        } else {
            ids.len().max(1)
        };
    }
    // shortcut: HTTP text uses UTF-8 bytes / 4 until the protocol carries a token count.
    let bytes: usize = [
        "text",
        "prompt",
        "messages",
        "tools",
        "input",
        "instructions",
        "query",
        "documents",
    ]
    .iter()
    .filter_map(|key| request.get(key))
    .map(text_bytes)
    .sum();
    let samples = request
        .get("n")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1) as usize;
    bytes.div_ceil(4).max(1).saturating_mul(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::BasicWorkerBuilder;

    fn workers() -> Vec<Arc<dyn Worker>> {
        (0..4)
            .map(|i| {
                Arc::new(BasicWorkerBuilder::new(format!("http://w{i}")).build()) as Arc<dyn Worker>
            })
            .collect()
    }

    fn sample(tokens: isize) -> Option<WorkerLoadSample> {
        usize::try_from(tokens).ok().map(|tokens| WorkerLoadSample {
            tokens,
            observed_at: Instant::now(),
            changed: true,
        })
    }

    fn report(policy: &LeastTokensPolicy, workers: &[Arc<dyn Worker>], values: &[isize]) {
        for (worker, &tokens) in workers.iter().zip(values) {
            policy.update_worker_load(worker, sample(tokens));
        }
    }

    fn begin_poll(policy: &LeastTokensPolicy, workers: &[Arc<dyn Worker>]) {
        for worker in workers {
            policy.begin_worker_load_update(worker);
        }
    }

    #[tokio::test]
    async fn failed_and_duplicate_polls_preserve_reservations_and_snapshot_age() {
        let policy = LeastTokensPolicy::new();
        let workers = workers();
        let at = Instant::now() - Duration::from_secs(3);
        let first = WorkerLoadSample {
            tokens: 0,
            observed_at: at,
            changed: true,
        };
        policy.update_worker_load(&workers[0], Some(first));
        policy.update_worker_load(&workers[1], sample(50));
        let info = SelectWorkerInfo {
            estimated_tokens: Some(100),
            ..Default::default()
        };
        policy.select_worker(&workers[..1], &info).await.unwrap();
        policy.begin_worker_load_update(&workers[0]);
        policy.update_worker_load(&workers[0], None);
        policy.begin_worker_load_update(&workers[0]);
        policy.update_worker_load(
            &workers[0],
            Some(WorkerLoadSample {
                changed: false,
                ..first
            }),
        );
        {
            let state = policy.state.lock();
            let load = &state.workers[&worker_key(&workers[0])];
            assert_eq!(load.reserved_tokens, 100);
            assert_eq!(load.reported.unwrap().1, at);
        }
        assert_eq!(policy.select_worker(&workers[..2], &info).await, Some(1));
        workers[1].increment_load();
        policy.update_worker_load(
            &workers[0],
            Some(WorkerLoadSample {
                observed_at: Instant::now() - LOAD_TTL - Duration::from_secs(1),
                changed: false,
                ..first
            }),
        );
        assert_eq!(
            policy.select_worker(&workers[..2], &info).await,
            Some(0),
            "stale restored data must use request counts"
        );
    }

    #[tokio::test]
    async fn replacing_worker_isolates_old_reports_and_cleanup_from_new_reservations() {
        let policy = LeastTokensPolicy::new();
        let workers = workers();
        report(&policy, &workers, &[0, 50, 500, 500]);
        let replacement: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::new(workers[0].url()).build());
        replacement.increment_load();
        let pool = [replacement.clone(), workers[1].clone()];
        let info = SelectWorkerInfo {
            estimated_tokens: Some(100),
            ..Default::default()
        };
        assert_eq!(
            policy.select_worker(&pool, &info).await,
            Some(1),
            "new instance must not inherit the old zero-token report"
        );
        policy
            .select_worker(std::slice::from_ref(&replacement), &info)
            .await
            .unwrap();
        policy.remove_worker_load(&workers[0]);
        // An already selected request or poll can still hold the old Arc.
        policy.begin_worker_load_update(&workers[0]);
        policy.update_worker_load(&workers[0], sample(0));
        policy.select_worker(&workers[..1], &info).await.unwrap();
        policy.remove_worker_load(&workers[0]);
        assert_eq!(
            policy.state.lock().workers[&worker_key(&replacement)].reserved_tokens,
            100
        );
        policy.update_worker_load(&replacement, sample(0));
        policy.begin_worker_load_update(&workers[1]);
        policy.update_worker_load(&workers[1], sample(50));
        assert_eq!(policy.select_worker(&pool, &info).await, Some(1));
    }

    #[tokio::test]
    async fn interleaved_pools_rotate_independently_even_after_poll_failures() {
        for valid in [false, true] {
            let policy = LeastTokensPolicy::new();
            let workers = workers();
            let mut selected = Vec::new();
            for _ in 0..6 {
                begin_poll(&policy, &workers);
                report(&policy, &workers, &[if valid { 0 } else { -1 }; 4]);
                let (_, prefill_guard) = policy
                    .select_worker_with_load_guard(&workers[..1], &SelectWorkerInfo::default())
                    .await
                    .unwrap();
                let (idx, decode_guard) = policy
                    .select_worker_with_load_guard(&workers[1..3], &SelectWorkerInfo::default())
                    .await
                    .unwrap();
                selected.push(idx);
                drop((prefill_guard, decode_guard));
            }
            assert_eq!(selected, [0, 1, 0, 1, 0, 1]);
        }
    }

    #[tokio::test]
    async fn independent_updates_preserve_other_workers_and_inflight_reservations() {
        let policy = LeastTokensPolicy::new();
        let workers = workers();
        report(&policy, &workers, &[0, 50, 500, 500]);
        policy.begin_worker_load_update(&workers[0]);
        let info = SelectWorkerInfo {
            estimated_tokens: Some(100),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        policy.update_worker_load(&workers[1], sample(50));
        policy.update_worker_load(&workers[0], sample(0));
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        policy.remove_worker_load(&workers[0]);
        assert!(!policy
            .state
            .lock()
            .workers
            .contains_key(&worker_key(&workers[0])));
    }

    #[tokio::test]
    async fn selects_global_minimum_and_refreshes_load() {
        let policy = LeastTokensPolicy::new();
        let workers = workers();
        report(&policy, &workers, &[100, 20, 60, 5]);
        assert_eq!(
            policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .await,
            Some(3)
        );
        begin_poll(&policy, &workers);
        report(&policy, &workers, &[0, 20, 60, 50]);
        assert_eq!(
            policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .await,
            Some(0)
        );
    }

    #[tokio::test]
    async fn keeps_reservations_created_while_poll_is_in_flight() {
        let policy = LeastTokensPolicy::new();
        let workers = workers();
        report(&policy, &workers, &[0, 50, 500, 500]);
        begin_poll(&policy, &workers);
        let info = SelectWorkerInfo {
            estimated_tokens: Some(100),
            ..Default::default()
        };
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
        report(&policy, &workers, &[0, 50, 500, 500]);
        assert_eq!(policy.select_worker(&workers, &info).await, Some(1));
        begin_poll(&policy, &workers);
        report(&policy, &workers, &[0, 50, 500, 500]);
        assert_eq!(policy.select_worker(&workers, &info).await, Some(0));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_requests_reserve_tokens_before_next_selection() {
        let policy = Arc::new(LeastTokensPolicy::new());
        let workers = workers();
        report(&policy, &workers, &[0, 0, 0, 0]);
        let barrier = Arc::new(tokio::sync::Barrier::new(80));
        let mut tasks = Vec::new();
        for _ in 0..80 {
            let (policy, workers, barrier) = (policy.clone(), workers.clone(), barrier.clone());
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                policy
                    .select_worker(
                        &workers,
                        &SelectWorkerInfo {
                            estimated_tokens: Some(100),
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap()
            }));
        }
        let mut counts = [0; 4];
        for task in tasks {
            counts[task.await.unwrap()] += 1;
        }
        assert_eq!(counts, [20; 4]);
    }

    #[tokio::test]
    async fn invalid_missing_and_stale_loads_use_request_counts_for_entire_pool() {
        for values in [&[100, -1, 0, 0][..], &[100][..], &[100, 0, 0, 0][..]] {
            let policy = LeastTokensPolicy::new();
            let workers = workers();
            for worker in &workers[1..] {
                worker.increment_load();
            }
            report(&policy, &workers, values);
            if values.len() == 4 && values[1] == 0 {
                policy
                    .state
                    .lock()
                    .workers
                    .get_mut(&worker_key(&workers[1]))
                    .unwrap()
                    .reported
                    .as_mut()
                    .unwrap()
                    .1 = Instant::now() - LOAD_TTL - Duration::from_secs(1);
            }
            assert_eq!(
                policy
                    .select_worker(&workers, &SelectWorkerInfo::default())
                    .await,
                Some(0)
            );
        }
    }

    #[tokio::test]
    async fn fallback_counts_each_request_once_and_survives_failed_polls() {
        let policy = LeastTokensPolicy::new();
        let workers = workers();
        let workers = &workers[..2];
        let old = [
            WorkerLoadGuard::new(workers[0].clone(), None),
            WorkerLoadGuard::new(workers[0].clone(), None),
        ];
        let (first, first_guard) = policy
            .select_worker_with_load_guard(workers, &SelectWorkerInfo::default())
            .await
            .unwrap();
        assert_eq!(first, 1);
        assert_eq!((workers[0].load(), workers[1].load()), (2, 1));
        let (second, second_guard) = policy
            .select_worker_with_load_guard(workers, &SelectWorkerInfo::default())
            .await
            .unwrap();
        assert_eq!(second, 1, "a recent request must not count twice");
        for _ in 0..3 {
            begin_poll(&policy, &workers);
            report(&policy, &workers, &[-1, -1]);
            assert_eq!((workers[0].load(), workers[1].load()), (2, 2));
        }
        drop((old, first_guard, second_guard));
        assert!(workers.iter().all(|w| w.load() == 0));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_fallback_selections_hold_load_until_guards_drop() {
        let policy = Arc::new(LeastTokensPolicy::new());
        let workers = workers();
        let barrier = Arc::new(tokio::sync::Barrier::new(80));
        let mut tasks = Vec::new();
        for _ in 0..80 {
            let (policy, workers, barrier) = (policy.clone(), workers.clone(), barrier.clone());
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                policy
                    .select_worker_with_load_guard(&workers, &SelectWorkerInfo::default())
                    .await
                    .unwrap()
            }));
        }
        let mut guards = Vec::new();
        let mut counts = [0; 4];
        for task in tasks {
            let (idx, guard) = task.await.unwrap();
            counts[idx] += 1;
            guards.push(guard);
        }
        assert_eq!(counts, [20; 4]);
        begin_poll(&policy, &workers);
        report(&policy, &workers, &[-1; 4]);
        assert!(workers.iter().all(|w| w.load() == 20));
        drop(guards);
        assert!(workers.iter().all(|w| w.load() == 0));
    }

    #[tokio::test]
    async fn one_worker_empty_pool_and_unhealthy_minimum() {
        let policy = LeastTokensPolicy::new();
        let workers = workers();
        assert_eq!(
            policy
                .select_worker(&[], &SelectWorkerInfo::default())
                .await,
            None
        );
        assert_eq!(
            policy
                .select_worker(&workers[..1], &SelectWorkerInfo::default())
                .await,
            Some(0)
        );
        report(&policy, &workers, &[0, 50, 10, 20]);
        workers[0].set_healthy(false);
        assert_eq!(
            policy
                .select_worker(&workers, &SelectWorkerInfo::default())
                .await,
            Some(2)
        );
    }
}

#[cfg(test)]
mod estimate_tests {
    use serde_json::json;

    use super::estimate_request_tokens;

    #[test]
    fn estimates_native_batches_and_text_without_output_limit() {
        assert_eq!(
            estimate_request_tokens(&json!({"input_ids": [12345, 2, 3], "max_new_tokens": 10000})),
            3
        );
        assert_eq!(
            estimate_request_tokens(&json!({"input_ids": [[1, 2], [3, 4, 5]]})),
            5
        );
        assert_eq!(
            estimate_request_tokens(&json!({"prompt": ["abcdefgh", "ijklmnop"], "n": 2})),
            8
        );
        assert_eq!(
            estimate_request_tokens(
                &json!({"messages": [{"role": "user", "content": "abcdefgh"}]})
            ),
            3
        );
        assert_eq!(estimate_request_tokens(&json!({"input": [[1, 2], [3]]})), 3);
        assert_eq!(
            estimate_request_tokens(
                &json!({"messages": [{"content": [{"type": "image_url", "image_url": {"url": "x".repeat(100000)}}]}]})
            ),
            3
        );
        assert_eq!(estimate_request_tokens(&json!({})), 1);
    }
}
