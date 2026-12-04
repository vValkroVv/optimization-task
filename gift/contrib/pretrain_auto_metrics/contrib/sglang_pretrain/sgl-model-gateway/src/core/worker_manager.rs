//! Worker Management Module
//!
//! Provides worker lifecycle operations and fan-out request utilities.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use axum::response::{IntoResponse, Response};
use futures::{
    future,
    stream::{self, FuturesUnordered, StreamExt},
};
use http::StatusCode;
use serde_json::Value;
use tokio::{
    sync::{watch, Mutex},
    task::JoinHandle,
};
use tracing::{debug, info, warn};

use crate::{
    core::{metrics_aggregator::MetricPack, ConnectionMode, Worker, WorkerRegistry, WorkerType},
    policies::{LoadBalancingPolicy, PolicyRegistry},
    protocols::worker_spec::{FlushCacheResult, WorkerLoadInfo, WorkerLoadsResult},
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONCURRENT: usize = 32;

/// Result of a fan-out request to a single worker
struct WorkerResponse {
    url: String,
    result: Result<reqwest::Response, reqwest::Error>,
}

/// Fan out requests to workers in parallel
async fn fan_out(
    workers: &[Arc<dyn Worker>],
    client: &reqwest::Client,
    endpoint: &str,
    method: reqwest::Method,
) -> Vec<WorkerResponse> {
    let futures: Vec<_> = workers
        .iter()
        .map(|worker| {
            let client = client.clone();
            let url = worker.url().to_string();
            let full_url = format!("{}/{}", url, endpoint);
            let api_key = worker.api_key().clone();
            let method = method.clone();

            async move {
                let mut req = client.request(method, &full_url).timeout(REQUEST_TIMEOUT);
                if let Some(key) = api_key {
                    req = req.bearer_auth(key);
                }
                WorkerResponse {
                    url,
                    result: req.send().await,
                }
            }
        })
        .collect();

    stream::iter(futures)
        .buffer_unordered(MAX_CONCURRENT)
        .collect()
        .await
}

pub enum EngineMetricsResult {
    Ok(String),
    Err(String),
}

impl IntoResponse for EngineMetricsResult {
    fn into_response(self) -> Response {
        match self {
            Self::Ok(text) => (StatusCode::OK, text).into_response(),
            Self::Err(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        }
    }
}

struct SnapshotProgress {
    id: String,
    sequence: u64,
    changed_at: Instant,
    retired: HashSet<String>,
}

struct WorkerLoadPoll {
    worker: Arc<dyn Worker>,
    dp_size: Option<usize>,
    metadata_retry_at: Option<Instant>,
    reports: HashMap<usize, SnapshotProgress>,
}

impl WorkerLoadPoll {
    fn new(worker: Arc<dyn Worker>) -> Self {
        Self {
            dp_size: worker.dp_size().or(worker.metadata().load_report_dp_size),
            worker,
            metadata_retry_at: Some(Instant::now()),
            reports: HashMap::new(),
        }
    }

    async fn fetch(
        &mut self,
        client: &reqwest::Client,
    ) -> Option<crate::policies::WorkerLoadSample> {
        let json = WorkerManager::fetch_load_response(
            client,
            self.worker.url(),
            self.worker.api_key().as_deref(),
        )
        .await?;
        if let Some(size) = json.get("dp_size") {
            self.dp_size = usize::try_from(size.as_u64()?)
                .ok()
                .filter(|&size| size > 0);
        } else if json.get("loads").is_some()
            && self.dp_size.is_none()
            && self
                .metadata_retry_at
                .is_some_and(|at| Instant::now() >= at)
        {
            // A timed-out fanout may still be queued inside the engine. Do not repeat it.
            self.metadata_retry_at = None;
            if let Ok(result) = tokio::time::timeout(
                REQUEST_TIMEOUT,
                crate::core::steps::worker::local::get_dp_info(
                    self.worker.url(),
                    self.worker.api_key().as_deref(),
                ),
            )
            .await
            {
                match result {
                    Ok(info) if info.dp_size > 0 => self.dp_size = Some(info.dp_size),
                    _ => self.metadata_retry_at = Some(Instant::now() + Duration::from_secs(10)),
                }
            }
        }
        let tokens = WorkerManager::token_load(&json, self.dp_size)?;
        let changed = self.check_freshness(&json)?;
        Some(crate::policies::WorkerLoadSample {
            tokens: usize::try_from(tokens).ok()?,
            observed_at: if json.pointer("/loads/0/snapshot_id").is_some() {
                self.reports
                    .values()
                    .map(|r| r.changed_at)
                    .min()
                    .unwrap_or_else(Instant::now)
            } else {
                Instant::now()
            },
            changed,
        })
    }

    fn check_freshness(&mut self, json: &Value) -> Option<bool> {
        let Some(ranks) = json.get("loads").and_then(Value::as_array) else {
            return Some(true); // Legacy aggregate responses have no snapshot identity.
        };
        if ranks
            .iter()
            .all(|r| r.get("snapshot_id").is_none() && r.get("snapshot_seq").is_none())
        {
            return Some(true);
        }
        let reports = ranks
            .iter()
            .map(|r| {
                let rank = usize::try_from(r.get("dp_rank")?.as_u64()?).ok()?;
                let id = r.get("snapshot_id")?.as_str()?;
                let seq = r.get("snapshot_seq")?.as_u64()?;
                if id.is_empty()
                    || seq == 0
                    || self.reports.get(&rank).is_some_and(|previous| {
                        previous.retired.contains(id)
                            || (previous.id == id && seq < previous.sequence)
                    })
                {
                    return None;
                }
                Some((rank, id, seq))
            })
            .collect::<Option<Vec<_>>>()?;
        let now = Instant::now();
        let mut changed = self.reports.len() != ranks.len();
        let mut fresh = true;
        for (rank, id, seq) in reports {
            let report = self.reports.entry(rank).or_insert_with(|| {
                changed = true;
                SnapshotProgress {
                    id: id.to_owned(),
                    sequence: seq,
                    changed_at: now,
                    retired: HashSet::new(),
                }
            });
            if report.id != id || seq > report.sequence {
                if report.id != id {
                    report
                        .retired
                        .insert(std::mem::replace(&mut report.id, id.to_owned()));
                }
                report.sequence = seq;
                report.changed_at = now;
                changed = true;
            }
            fresh &= now.duration_since(report.changed_at) <= Duration::from_secs(10);
        }
        self.reports.retain(|&rank, _| rank < ranks.len());
        fresh.then_some(changed)
    }
}

pub struct WorkerManager;

impl WorkerManager {
    pub fn get_worker_urls(registry: &Arc<WorkerRegistry>) -> Vec<String> {
        registry
            .get_all()
            .iter()
            .map(|w| w.url().to_string())
            .collect()
    }

    pub async fn flush_cache_all(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> FlushCacheResult {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        let http_workers: Vec<_> = workers
            .into_iter()
            .filter(|w| matches!(w.connection_mode(), ConnectionMode::Http))
            .collect();

        if http_workers.is_empty() {
            return FlushCacheResult {
                successful: vec![],
                failed: vec![],
                total_workers,
                http_workers: 0,
                message: "No HTTP workers available for cache flush".to_string(),
            };
        }

        info!(
            "Flushing cache on {} HTTP workers (out of {} total)",
            http_workers.len(),
            total_workers
        );

        let responses = fan_out(&http_workers, client, "flush_cache", reqwest::Method::POST).await;

        let mut successful = Vec::new();
        let mut failed = Vec::new();

        for resp in responses {
            match resp.result {
                Ok(r) if r.status().is_success() => successful.push(resp.url),
                Ok(r) => failed.push((resp.url, format!("HTTP {}", r.status()))),
                Err(e) => failed.push((resp.url, e.to_string())),
            }
        }

        let message = if failed.is_empty() {
            format!(
                "Successfully flushed cache on all {} HTTP workers",
                successful.len()
            )
        } else {
            format!(
                "Cache flush: {} succeeded, {} failed",
                successful.len(),
                failed.len()
            )
        };

        info!("{}", message);

        FlushCacheResult {
            successful,
            failed,
            total_workers,
            http_workers: http_workers.len(),
            message,
        }
    }

    pub async fn get_all_worker_loads(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> WorkerLoadsResult {
        let workers = worker_registry.get_all();
        let total_workers = workers.len();

        let futures: Vec<_> = workers
            .iter()
            .map(|worker| {
                let url = worker.url().to_string();
                let api_key = worker.api_key().clone();
                let worker_type = match worker.worker_type() {
                    WorkerType::Regular => None,
                    WorkerType::Prefill { .. } => Some("prefill".to_string()),
                    WorkerType::Decode => Some("decode".to_string()),
                };
                let is_http = matches!(worker.connection_mode(), ConnectionMode::Http);
                let client = client.clone();
                let dp_size = worker.dp_size().or(worker.metadata().load_report_dp_size);

                async move {
                    let load = if is_http {
                        Self::parse_load_response(&client, &url, api_key.as_deref(), dp_size).await
                    } else {
                        -1
                    };
                    WorkerLoadInfo {
                        worker: url,
                        worker_type,
                        load,
                    }
                }
            })
            .collect();

        let loads = future::join_all(futures).await;
        let successful = loads.iter().filter(|l| l.load >= 0).count();
        let failed = loads.iter().filter(|l| l.load < 0).count();

        WorkerLoadsResult {
            loads,
            total_workers,
            successful,
            failed,
        }
    }

    async fn parse_load_response(
        client: &reqwest::Client,
        url: &str,
        api_key: Option<&str>,
        dp_size: Option<usize>,
    ) -> isize {
        Self::fetch_load_response(client, url, api_key)
            .await
            .and_then(|json| Self::token_load(&json, dp_size))
            .unwrap_or(-1)
    }

    async fn fetch_load_response(
        client: &reqwest::Client,
        url: &str,
        api_key: Option<&str>,
    ) -> Option<Value> {
        let mut req = client
            .get(format!("{url}/v1/loads?include=core"))
            .timeout(REQUEST_TIMEOUT);
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }
        req.send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .json()
            .await
            .ok()
    }

    fn token_load(json: &Value, dp_size: Option<usize>) -> Option<isize> {
        if let Some(loads) = json.get("loads") {
            let ranks = loads.as_array()?;
            let dp_size = if let Some(size) = json.get("dp_size") {
                usize::try_from(size.as_u64()?).ok()?
            } else {
                dp_size?
            };
            if dp_size == 0 || ranks.len() != dp_size {
                return None;
            }
            let mut seen = HashSet::new();
            ranks.iter().try_fold(0isize, |total, rank| {
                let dp_rank = match rank.get("dp_rank") {
                    Some(rank) => usize::try_from(rank.as_u64()?).ok()?,
                    None if dp_size == 1
                        && json.get("dp_size").is_none()
                        && json.get("aggregate").is_some()
                        && rank.get("snapshot_id").is_none()
                        && rank.get("snapshot_seq").is_none() =>
                    {
                        0
                    }
                    None => return None,
                };
                if dp_rank >= dp_size || !seen.insert(dp_rank) {
                    return None;
                }
                let tokens = isize::try_from(rank.get("num_total_tokens")?.as_u64()?).ok()?;
                total.checked_add(tokens)
            })
        } else {
            let tokens = json.get("aggregate")?.get("total_tokens")?.as_u64()?;
            isize::try_from(tokens).ok()
        }
    }

    pub async fn get_engine_metrics(
        worker_registry: &WorkerRegistry,
        client: &reqwest::Client,
    ) -> EngineMetricsResult {
        let workers = worker_registry.get_all();

        if workers.is_empty() {
            return EngineMetricsResult::Err("No available workers".to_string());
        }

        let responses = fan_out(&workers, client, "metrics", reqwest::Method::GET).await;

        let mut metric_packs = Vec::new();
        for resp in responses {
            if let Ok(r) = resp.result {
                if r.status().is_success() {
                    if let Ok(text) = r.text().await {
                        metric_packs.push(MetricPack {
                            labels: vec![("worker_addr".into(), resp.url)],
                            metrics_text: text,
                        });
                    }
                }
            }
        }

        if metric_packs.is_empty() {
            return EngineMetricsResult::Err("All backend requests failed".to_string());
        }

        match crate::core::metrics_aggregator::aggregate_metrics(metric_packs) {
            Ok(text) => EngineMetricsResult::Ok(text),
            Err(e) => EngineMetricsResult::Err(format!("Failed to aggregate metrics: {}", e)),
        }
    }
}

/// Load monitoring service that periodically fetches worker loads
pub struct LoadMonitor {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    client: reqwest::Client,
    interval: Duration,
    tx: watch::Sender<HashMap<String, isize>>,
    rx: watch::Receiver<HashMap<String, isize>>,
    monitor_handle: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl LoadMonitor {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        interval_secs: u64,
    ) -> Self {
        let (tx, rx) = watch::channel(HashMap::new());

        Self {
            worker_registry,
            policy_registry,
            client,
            interval: Duration::from_secs(interval_secs),
            tx,
            rx,
            monitor_handle: Arc::new(Mutex::new(None)),
        }
    }

    pub async fn start(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if handle_guard.is_some() {
            debug!("Load monitoring already running");
            return;
        }

        info!(
            "Starting load monitoring with interval: {:?}",
            self.interval
        );

        let worker_registry = Arc::clone(&self.worker_registry);
        let policy_registry = Arc::clone(&self.policy_registry);
        let client = self.client.clone();
        let interval = self.interval;
        let tx = self.tx.clone();

        let handle = tokio::spawn(async move {
            Self::monitor_loop(worker_registry, policy_registry, client, interval, tx).await;
        });

        *handle_guard = Some(handle);
    }

    pub async fn stop(&self) {
        let mut handle_guard = self.monitor_handle.lock().await;
        if let Some(handle) = handle_guard.take() {
            info!("Stopping load monitoring");
            handle.abort();
            let _ = handle.await; // Wait for task to finish
        }
    }

    pub fn subscribe(&self) -> watch::Receiver<HashMap<String, isize>> {
        self.rx.clone()
    }

    async fn monitor_loop(
        worker_registry: Arc<WorkerRegistry>,
        policy_registry: Arc<PolicyRegistry>,
        client: reqwest::Client,
        interval: Duration,
        tx: watch::Sender<HashMap<String, isize>>,
    ) {
        let mut pending = FuturesUnordered::new();
        let mut active: HashMap<String, Arc<dyn Worker>> = HashMap::new();
        let mut reconcile = tokio::time::interval(Duration::from_secs(1));
        reconcile.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = reconcile.tick() => {
                    let policies = policy_registry.get_load_aware_policies();
                    let workers: HashMap<_, _> = if policies.is_empty() {
                        HashMap::new()
                    } else {
                        worker_registry.get_all().into_iter()
                            .map(|w| (w.url().to_owned(), w)).collect()
                    };
                    active.retain(|url, worker| {
                        if workers.get(url).is_some_and(|w| Arc::ptr_eq(w, worker)) {
                            true
                        } else {
                            for policy in &policies {
                                policy.remove_worker_load(worker);
                            }
                            tx.send_modify(|loads| { loads.remove(url); });
                            false
                        }
                    });
                    if policies.is_empty() {
                        pending.clear();
                    }
                    for (url, worker) in workers {
                        if let std::collections::hash_map::Entry::Vacant(entry) = active.entry(url) {
                            if matches!(worker.connection_mode(), ConnectionMode::Http) {
                                pending.push(Self::poll_worker(
                                    WorkerLoadPoll::new(worker.clone()), client.clone(),
                                    policy_registry.clone(), worker_registry.clone(), Duration::ZERO,
                                ));
                            } else {
                                for policy in &policies {
                                    policy.update_worker_load(&worker, None);
                                }
                                tx.send_modify(|loads| { loads.insert(worker.url().to_owned(), -1); });
                            }
                            entry.insert(worker);
                        }
                    }
                }
                Some((poll, policies, sample)) = pending.next(), if !pending.is_empty() => {
                    let url = poll.worker.url();
                    if !worker_registry.get_by_url(url)
                        .is_some_and(|w| Arc::ptr_eq(&w, &poll.worker))
                        || !active.get(url).is_some_and(|w| Arc::ptr_eq(w, &poll.worker)) {
                        continue;
                    }
                    let load = sample.as_ref().map_or(-1, |s| s.tokens as isize);
                    for policy in &policies {
                        policy.update_worker_load(&poll.worker, sample);
                    }
                    tx.send_modify(|loads| { loads.insert(url.to_owned(), load); });
                    if load < 0 {
                        warn!(worker = url, "Load polling failed or snapshot is stale");
                    }
                    let delay = if policies.iter().any(|p| p.name() == "least_tokens") {
                        Duration::from_secs(1)
                    } else {
                        interval
                    };
                    pending.push(Self::poll_worker(poll, client.clone(), policy_registry.clone(), worker_registry.clone(), delay));
                }
            }
        }
    }

    async fn poll_worker(
        mut poll: WorkerLoadPoll,
        client: reqwest::Client,
        registry: Arc<PolicyRegistry>,
        workers: Arc<WorkerRegistry>,
        delay: Duration,
    ) -> (
        WorkerLoadPoll,
        Vec<Arc<dyn LoadBalancingPolicy>>,
        Option<crate::policies::WorkerLoadSample>,
    ) {
        tokio::time::sleep(delay).await;
        if !workers
            .get_by_url(poll.worker.url())
            .is_some_and(|w| Arc::ptr_eq(&w, &poll.worker))
        {
            return (poll, Vec::new(), None);
        }
        let policies = registry.get_load_aware_policies();
        for policy in &policies {
            policy.begin_worker_load_update(&poll.worker);
        }
        let load = poll.fetch(&client).await;
        (poll, policies, load)
    }

    pub async fn is_running(&self) -> bool {
        let handle_guard = self.monitor_handle.lock().await;
        handle_guard.is_some()
    }
}

impl Drop for LoadMonitor {
    fn drop(&mut self) {
        if let Ok(mut handle_guard) = self.monitor_handle.try_lock() {
            if let Some(handle) = handle_guard.take() {
                handle.abort();
            }
        }
    }
}

#[cfg(test)]
mod least_tokens_tests {
    use serde_json::json;

    use super::*;

    #[tokio::test]
    async fn timed_out_legacy_discovery_does_not_queue_more_fanouts() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::routing::get;
        let attempts = Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new()
            .route(
                "/v1/loads",
                get(|| async { axum::Json(json!({"loads": []})) }),
            )
            .route(
                "/server_info",
                get({
                    let attempts = attempts.clone();
                    move || {
                        let attempts = attempts.clone();
                        async move {
                            attempts.fetch_add(1, Ordering::SeqCst);
                            std::future::pending::<StatusCode>().await
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker = Arc::new(
            crate::core::BasicWorkerBuilder::new(format!(
                "http://{}",
                listener.local_addr().unwrap()
            ))
            .build(),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut poll = WorkerLoadPoll::new(worker);
        let client = reqwest::Client::new();
        assert!(poll.fetch(&client).await.is_none());
        assert!(poll.metadata_retry_at.is_none());
        for _ in 0..3 {
            tokio::time::timeout(Duration::from_secs(1), poll.fetch(&client))
                .await
                .unwrap();
        }
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        server.abort();
    }

    #[tokio::test]
    async fn duplicate_snapshot_restores_policy_after_http_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::routing::get;

        use crate::{core::BasicWorkerBuilder, policies::SelectWorkerInfo};
        for config in [
            crate::config::PolicyConfig::LeastTokens,
            crate::config::PolicyConfig::PowerOfTwo {
                load_check_interval_secs: 1,
            },
        ] {
            let requests = Arc::new(AtomicUsize::new(0));
            let app = axum::Router::new().route(
                "/v1/loads",
                get({
                    let requests = requests.clone();
                    move || {
                        let requests = requests.clone();
                        async move {
                            if requests.fetch_add(1, Ordering::SeqCst) == 1 {
                                return StatusCode::SERVICE_UNAVAILABLE.into_response();
                            }
                            axum::Json(json!({"dp_size": 1, "loads": [{"dp_rank": 0,
                        "num_total_tokens": 1000, "snapshot_id": "engine", "snapshot_seq": 1}]}))
                            .into_response()
                        }
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("http://{}", listener.local_addr().unwrap()))
                    .build(),
            );
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let workers = Arc::new(WorkerRegistry::new());
            workers.register(worker.clone());
            let policies = Arc::new(PolicyRegistry::new(config));
            let policy = policies.get_default_policy();
            let monitor = LoadMonitor::new(workers, policies, reqwest::Client::new(), 1);
            let mut updates = monitor.subscribe();
            monitor.start().await;
            for expected in [1000, -1, 1000] {
                tokio::time::timeout(
                    Duration::from_secs(3),
                    updates.wait_for(|loads| loads.get(worker.url()) == Some(&expected)),
                )
                .await
                .unwrap()
                .unwrap();
            }
            let other: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://other").build());
            other.increment_load();
            policy.update_worker_load(
                &other,
                Some(crate::policies::WorkerLoadSample {
                    tokens: 50,
                    observed_at: Instant::now(),
                    changed: true,
                }),
            );
            assert_eq!(
                policy
                    .select_worker(&[worker, other], &SelectWorkerInfo::default())
                    .await,
                Some(1)
            );
            monitor.stop().await;
            server.abort();
        }
    }

    #[test]
    fn legacy_single_rank_may_omit_rank_but_modern_reports_may_not() {
        let legacy = json!({"dp_rank_count": 1, "loads": [{"num_total_tokens": 42}], "aggregate": {"total_tokens": 42}});
        assert_eq!(WorkerManager::token_load(&legacy, Some(1)), Some(42));
        assert_eq!(WorkerManager::token_load(&legacy, Some(2)), None);
        assert_eq!(WorkerManager::token_load(&legacy, None), None);
        for metadata in [
            json!({"dp_size": 1}),
            json!({"snapshot_id": "engine"}),
            json!({"snapshot_seq": 1}),
        ] {
            let mut modern = legacy.clone();
            if metadata.get("dp_size").is_some() {
                modern["dp_size"] = json!(1);
            } else {
                modern["loads"][0]
                    .as_object_mut()
                    .unwrap()
                    .extend(metadata.as_object().unwrap().clone());
            }
            assert_eq!(WorkerManager::token_load(&modern, Some(1)), None);
        }
    }

    #[tokio::test]
    async fn discovers_missing_size_without_repolling_confirmed_legacy_metadata() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::routing::get;
        let attempts = Arc::new(AtomicUsize::new(0));
        let size = Arc::new(AtomicUsize::new(1));
        let app = axum::Router::new()
            .route(
                "/server_info",
                get({
                    let attempts = attempts.clone();
                    let size = size.clone();
                    move || {
                        let attempts = attempts.clone();
                        let size = size.clone();
                        async move {
                            if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                                (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({})))
                            } else {
                                (
                                    StatusCode::OK,
                                    axum::Json(json!({"dp_size": size.load(Ordering::SeqCst)})),
                                )
                            }
                        }
                    }
                }),
            )
            .route(
                "/v1/loads",
                get({
                    let size = size.clone();
                    move || {
                        let size = size.clone();
                        async move {
                            axum::Json(json!({"loads": (0..size.load(Ordering::SeqCst)).map(|rank|
                        json!({"dp_rank": rank, "num_total_tokens": 10})
                    ).collect::<Vec<_>>()}))
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker = Arc::new(
            crate::core::BasicWorkerBuilder::new(format!(
                "http://{}",
                listener.local_addr().unwrap()
            ))
            .build(),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut poll = WorkerLoadPoll::new(worker);
        let client = reqwest::Client::new();
        assert_eq!(poll.fetch(&client).await.map(|sample| sample.tokens), None);
        assert_eq!(poll.fetch(&client).await.map(|sample| sample.tokens), None);
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            1,
            "failed discovery is rate limited"
        );
        poll.metadata_retry_at = Some(Instant::now());
        assert_eq!(
            poll.fetch(&client).await.map(|sample| sample.tokens),
            Some(10)
        );
        assert_eq!(
            poll.fetch(&client).await.map(|sample| sample.tokens),
            Some(10)
        );
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            2,
            "known size must not be fetched every poll"
        );
        size.store(0, Ordering::SeqCst);
        for _ in 0..3 {
            poll.metadata_retry_at = Some(Instant::now());
            assert!(poll.fetch(&client).await.is_none());
        }
        assert_eq!(
            attempts.load(Ordering::SeqCst),
            2,
            "an incomplete report must not trigger fanout"
        );
        size.store(2, Ordering::SeqCst);
        assert!(
            poll.fetch(&client).await.is_none(),
            "legacy size changes require re-registration"
        );
        let mut replacement_poll = WorkerLoadPoll::new(poll.worker.clone());
        assert_eq!(replacement_poll.fetch(&client).await.unwrap().tokens, 20);
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        server.abort();
    }

    #[test]
    fn legacy_response_does_not_forget_retired_snapshot_generations() {
        let worker = Arc::new(crate::core::BasicWorkerBuilder::new("http://worker").build());
        let mut poll = WorkerLoadPoll::new(worker);
        let report =
            |id, seq| json!({"loads": [{"dp_rank": 0, "snapshot_id": id, "snapshot_seq": seq}]});
        assert_eq!(poll.check_freshness(&report("old", 1)), Some(true));
        assert_eq!(poll.check_freshness(&report("new", 2)), Some(true));
        assert_eq!(
            poll.check_freshness(&json!({"aggregate": {"total_tokens": 0}})),
            Some(true)
        );
        assert_eq!(poll.check_freshness(&report("old", 3)), None);
        assert_eq!(poll.check_freshness(&report("new", 1)), None);
        assert_eq!(poll.check_freshness(&report("new", 2)), Some(false));
    }

    #[test]
    fn snapshot_freshness_requires_progress_from_every_rank() {
        let worker = Arc::new(crate::core::BasicWorkerBuilder::new("http://worker").build());
        let mut poll = WorkerLoadPoll::new(worker);
        let report = |id: &str, first, second| {
            json!({"loads": [
                {"dp_rank": 0, "snapshot_id": id, "snapshot_seq": first},
                {"dp_rank": 1, "snapshot_id": id, "snapshot_seq": second}
            ]})
        };
        assert_eq!(poll.check_freshness(&report("first", 1, 1)), Some(true));
        assert_eq!(poll.check_freshness(&report("first", 1, 1)), Some(false));
        for value in poll.reports.values_mut() {
            value.changed_at = Instant::now() - Duration::from_secs(11);
        }
        assert_eq!(poll.check_freshness(&report("first", 1, 1)), None);
        assert_eq!(poll.check_freshness(&report("first", 2, 1)), None);
        assert_eq!(poll.check_freshness(&report("first", 2, 2)), Some(true));
        assert_eq!(poll.check_freshness(&report("first", 1, 2)), None);
        assert_eq!(
            poll.check_freshness(&report("replacement", 1, 1)),
            Some(true)
        );
        assert_eq!(poll.check_freshness(&report("first", 3, 3)), None);
        assert_eq!(
            poll.check_freshness(&json!({"loads": [
                {"dp_rank": 0, "snapshot_id": "replacement", "snapshot_seq": 1}
            ]})),
            Some(true),
            "removing a rank changes the aggregate even without sequence progress"
        );
        assert_eq!(
            poll.check_freshness(&json!({"loads": [
                {"dp_rank": 0, "snapshot_id": "replacement", "snapshot_seq": 0}
            ]})),
            None
        );
    }

    #[tokio::test]
    async fn removed_grpc_workers_release_policy_state() {
        use crate::{core::BasicWorkerBuilder, policies::SelectWorkerInfo};
        let make_worker = |url| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc { port: Some(50051) })
                    .build(),
            )
        };
        let first = make_worker("http://first");
        let other = make_worker("http://other");
        let workers = Arc::new(WorkerRegistry::new());
        workers.register(first.clone());
        workers.register(other.clone());
        let policies = Arc::new(PolicyRegistry::new(
            crate::config::PolicyConfig::LeastTokens,
        ));
        let policy = policies.get_default_policy();
        let monitor = LoadMonitor::new(workers.clone(), policies, reqwest::Client::new(), 30);
        let mut updates = monitor.subscribe();
        monitor.start().await;
        tokio::time::timeout(
            Duration::from_secs(2),
            updates.wait_for(|loads| loads.len() == 2),
        )
        .await
        .unwrap()
        .unwrap();
        let info = SelectWorkerInfo::default();
        policy
            .select_worker(std::slice::from_ref(&other), &info)
            .await
            .unwrap();
        policy
            .select_worker(std::slice::from_ref(&first), &info)
            .await
            .unwrap();
        workers.remove_by_url(first.url());
        tokio::time::timeout(
            Duration::from_secs(2),
            updates.wait_for(|loads| !loads.contains_key(first.url())),
        )
        .await
        .unwrap()
        .unwrap();
        let replacement = make_worker(first.url());
        workers.register(replacement.clone());
        assert_eq!(
            policy.select_worker(&[replacement, other], &info).await,
            Some(0)
        );
        monitor.stop().await;
    }

    #[tokio::test]
    async fn retired_poll_cannot_reset_replacement_reservations() {
        use crate::{core::BasicWorkerBuilder, policies::SelectWorkerInfo};
        let old: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://replaced").build());
        let replacement: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::new("http://replaced").build());
        let other: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://other").build());
        let workers = Arc::new(WorkerRegistry::new());
        workers.register(replacement.clone());
        workers.register(other.clone());
        let registry = Arc::new(PolicyRegistry::new(
            crate::config::PolicyConfig::LeastTokens,
        ));
        let policy = registry.get_default_policy();
        policy.update_worker_load(
            &replacement,
            Some(crate::policies::WorkerLoadSample {
                tokens: 0,
                observed_at: Instant::now(),
                changed: true,
            }),
        );
        policy.update_worker_load(
            &other,
            Some(crate::policies::WorkerLoadSample {
                tokens: 50,
                observed_at: Instant::now(),
                changed: true,
            }),
        );
        policy.begin_worker_load_update(&replacement);
        let info = SelectWorkerInfo {
            estimated_tokens: Some(100),
            ..Default::default()
        };
        policy
            .select_worker(std::slice::from_ref(&replacement), &info)
            .await
            .unwrap();
        let (_, policies, sample) = LoadMonitor::poll_worker(
            WorkerLoadPoll::new(old),
            reqwest::Client::new(),
            registry,
            workers,
            Duration::ZERO,
        )
        .await;
        assert!(policies.is_empty());
        assert!(sample.is_none());
        policy.update_worker_load(
            &replacement,
            Some(crate::policies::WorkerLoadSample {
                tokens: 0,
                observed_at: Instant::now(),
                changed: true,
            }),
        );
        assert_eq!(
            policy.select_worker(&[replacement, other], &info).await,
            Some(1)
        );
    }

    #[tokio::test]
    async fn repeated_snapshot_does_not_clear_reservations() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::routing::get;

        use crate::{core::BasicWorkerBuilder, policies::SelectWorkerInfo};
        let requests = Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new().route(
            "/v1/loads",
            get({
                let requests = requests.clone();
                move || {
                    let requests = requests.clone();
                    async move {
                        requests.fetch_add(1, Ordering::SeqCst);
                        axum::Json(json!({"dp_size": 1, "loads": [{"dp_rank": 0,
                    "num_total_tokens": 0, "snapshot_id": "engine", "snapshot_seq": 1}]}))
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{}", listener.local_addr().unwrap())).build(),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let workers = Arc::new(WorkerRegistry::new());
        workers.register(worker.clone());
        let policies = Arc::new(PolicyRegistry::new(
            crate::config::PolicyConfig::LeastTokens,
        ));
        let policy = policies.get_default_policy();
        let monitor = LoadMonitor::new(workers, policies, reqwest::Client::new(), 30);
        let mut updates = monitor.subscribe();
        monitor.start().await;
        tokio::time::timeout(Duration::from_secs(2), updates.changed())
            .await
            .unwrap()
            .unwrap();
        let info = SelectWorkerInfo {
            estimated_tokens: Some(100),
            ..Default::default()
        };
        policy
            .select_worker(std::slice::from_ref(&worker), &info)
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), updates.changed())
            .await
            .unwrap()
            .unwrap();
        assert!(requests.load(Ordering::SeqCst) >= 2);
        let other: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://other").build());
        policy.update_worker_load(
            &other,
            Some(crate::policies::WorkerLoadSample {
                tokens: 50,
                observed_at: Instant::now(),
                changed: true,
            }),
        );
        assert_eq!(policy.select_worker(&[worker, other], &info).await, Some(1));
        monitor.stop().await;
        server.abort();
    }

    #[tokio::test]
    async fn slow_prefill_does_not_delay_successive_decode_updates() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::routing::get;
        let entered = Arc::new(tokio::sync::Notify::new());
        let samples = Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new()
            .route(
                "/prefill/v1/loads",
                get({
                    let entered = entered.clone();
                    move || {
                        let entered = entered.clone();
                        async move {
                            entered.notify_one();
                            std::future::pending::<axum::Json<Value>>().await
                        }
                    }
                }),
            )
            .route(
                "/decode/v1/loads",
                get({
                    let samples = samples.clone();
                    move || {
                        let samples = samples.clone();
                        async move {
                            axum::Json(json!({"loads": [{"dp_rank": 0,
                        "num_total_tokens": samples.fetch_add(1, Ordering::SeqCst) + 1}]}))
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let registry = Arc::new(WorkerRegistry::new());
        for (role, kind) in [
            (
                "prefill",
                WorkerType::Prefill {
                    bootstrap_port: None,
                },
            ),
            ("decode", WorkerType::Decode),
        ] {
            registry.register(Arc::new(
                crate::core::BasicWorkerBuilder::new(format!("{base}/{role}"))
                    .worker_type(kind)
                    .load_report_dp_size(Some(1))
                    .build(),
            ));
        }
        let policies = Arc::new(PolicyRegistry::new(
            crate::config::PolicyConfig::LeastTokens,
        ));
        let monitor = LoadMonitor::new(registry, policies, reqwest::Client::new(), 30);
        let mut updates = monitor.subscribe();
        monitor.start().await;
        tokio::time::timeout(Duration::from_secs(1), entered.notified())
            .await
            .unwrap();
        tokio::time::timeout(
            Duration::from_secs(3),
            updates.wait_for(|loads| {
                loads
                    .get(&format!("{base}/decode"))
                    .is_some_and(|&n| n >= 2)
            }),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(!updates.borrow().contains_key(&format!("{base}/prefill")));
        monitor.stop().await;
        server.abort();
    }

    #[test]
    fn parses_engine_rank_loads_and_legacy_aggregate() {
        assert_eq!(
            WorkerManager::token_load(
                &json!({"loads": [
                    {"dp_rank": 0, "num_total_tokens": 123},
                    {"dp_rank": 1, "num_total_tokens": 456}
                ]}),
                Some(2)
            ),
            Some(579)
        );
        assert_eq!(
            WorkerManager::token_load(&json!({"aggregate": {"total_tokens": 42}}), None),
            Some(42)
        );
        for invalid in [
            json!({}),
            json!({"loads": []}),
            json!({"loads": [{"dp_rank": 0}]}),
            json!({"loads": [{"dp_rank": 0, "num_total_tokens": -1}]}),
            json!({"aggregate": {"total_tokens": -1}}),
            json!({"loads": [{"dp_rank": 0, "num_total_tokens": 2}, {"dp_rank": 0, "num_total_tokens": 3}]}),
            json!({"loads": [{"dp_rank": 0, "num_total_tokens": isize::MAX}, {"dp_rank": 1, "num_total_tokens": 1}]}),
        ] {
            assert_eq!(
                WorkerManager::token_load(&invalid, Some(2)),
                None,
                "{invalid}"
            );
        }
    }

    #[test]
    fn advertised_size_recovers_diagnostic_loads_without_discovery() {
        let complete = json!({"dp_size": 2, "loads": [
            {"dp_rank": 0, "num_total_tokens": 3},
            {"dp_rank": 1, "num_total_tokens": 7}
        ]});
        for discovered in [None, Some(1), Some(2)] {
            assert_eq!(WorkerManager::token_load(&complete, discovered), Some(10));
        }
        assert_eq!(
            WorkerManager::token_load(
                &json!({"dp_size": 2, "loads": [
                    {"dp_rank": 0, "num_total_tokens": 3}
                ]}),
                Some(1)
            ),
            None
        );
    }

    #[test]
    fn rejects_partial_unknown_and_out_of_range_rank_reports() {
        let partial = json!({"loads": [{"dp_rank": 0, "num_total_tokens": 0}]});
        assert_eq!(WorkerManager::token_load(&partial, Some(4)), None);
        assert_eq!(WorkerManager::token_load(&partial, None), None);
        assert_eq!(WorkerManager::token_load(&partial, Some(0)), None);
        assert_eq!(WorkerManager::token_load(&partial, Some(1)), Some(0));
        let wrong_rank = json!({"loads": [
            {"dp_rank": 0, "num_total_tokens": 0},
            {"dp_rank": 2, "num_total_tokens": 1}
        ]});
        assert_eq!(WorkerManager::token_load(&wrong_rank, Some(2)), None);
        let complete = json!({"loads": [
            {"dp_rank": 1, "num_total_tokens": 37},
            {"dp_rank": 0, "num_total_tokens": 5}
        ]});
        assert_eq!(WorkerManager::token_load(&complete, Some(2)), Some(42));
    }

    #[tokio::test]
    async fn polling_http_errors_bad_json_and_success() {
        use axum::{routing::get, Router};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .route(
                "/ok/v1/loads",
                get(|| async {
                    axum::Json(json!({"loads": [{"dp_rank": 0, "num_total_tokens": 12}]}))
                }),
            )
            .route("/bad/v1/loads", get(|| async { "bad json" }))
            .route(
                "/error/v1/loads",
                get(|| async { StatusCode::SERVICE_UNAVAILABLE }),
            )
            .route(
                "/slow/v1/loads",
                get(|| async {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                    "{}"
                }),
            );
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::new();
        for (path, expected) in [("ok", 12), ("bad", -1), ("error", -1), ("slow", -1)] {
            assert_eq!(
                WorkerManager::parse_load_response(
                    &client,
                    &format!("http://{addr}/{path}"),
                    None,
                    Some(1)
                )
                .await,
                expected
            );
        }
        for (dp_size, expected) in [(Some(1), 12), (Some(4), -1), (None, -1)] {
            let registry = WorkerRegistry::new();
            registry.register(Arc::new(
                crate::core::BasicWorkerBuilder::new(format!("http://{addr}/ok"))
                    .load_report_dp_size(dp_size)
                    // An operator label must not override the engine's discovered size.
                    .label("dp_size", "1")
                    .build(),
            ));
            let result = WorkerManager::get_all_worker_loads(&registry, &client).await;
            assert_eq!(result.loads[0].load, expected, "dp_size={dp_size:?}");
        }
        task.abort();
        let _ = task.await;
        assert_eq!(
            WorkerManager::parse_load_response(&client, &format!("http://{addr}"), None, Some(1))
                .await,
            -1
        );
    }

    #[tokio::test]
    async fn monitor_updates_decode_only_policy() {
        use axum::{routing::get, Router};

        use crate::{config::PolicyConfig, core::BasicWorkerBuilder, policies::SelectWorkerInfo};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route(
                        "/busy/v1/loads",
                        get(|| async {
                            axum::Json(json!({"loads": [{"dp_rank": 0, "num_total_tokens": 170}]}))
                        }),
                    )
                    .route(
                        "/light/v1/loads",
                        get(|| async {
                            axum::Json(json!({"loads": [{"dp_rank": 0, "num_total_tokens": 17}]}))
                        }),
                    ),
            )
            .await
            .unwrap()
        });
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}/light"))
                .worker_type(WorkerType::Decode)
                .load_report_dp_size(Some(1))
                .build(),
        );
        worker.increment_load();
        registry.register(worker.clone());
        let busy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}/busy"))
                .worker_type(WorkerType::Decode)
                .load_report_dp_size(Some(1))
                .build(),
        );
        registry.register(busy.clone());
        let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
        let decode = crate::policies::PolicyFactory::create_from_config(&PolicyConfig::LeastTokens);
        policies.set_decode_policy(decode.clone());
        assert_eq!(policies.get_load_aware_policies().len(), 1);
        let monitor = LoadMonitor::new(registry, policies, reqwest::Client::new(), 30);
        let mut updates = monitor.subscribe();
        monitor.start().await;
        tokio::time::timeout(
            Duration::from_secs(3),
            updates.wait_for(|loads| loads.len() == 2),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(updates.borrow().get(worker.url()), Some(&17));
        assert_eq!(
            decode
                .select_worker(&[busy, worker], &SelectWorkerInfo::default())
                .await,
            Some(1)
        );
        monitor.stop().await;
        task.abort();
    }
}
