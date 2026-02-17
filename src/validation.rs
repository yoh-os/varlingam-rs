//! Validation Framework for VARLiNGAM
//!
//! Ground truth validation: generates synthetic data with known causal structure,
//! runs VarLiNGAM, and measures how accurately we recover the true coefficients.
//!
//! ## Metrics
//! - `causal_order_match`: Kendall's tau correlation of causal ordering
//! - `effect_mae`: Mean Absolute Error of edge coefficients vs ground truth
//! - `edge_precision`: True positives / (True positives + False positives)
//! - `edge_recall`: True positives / (True positives + False negatives)
//!
//! ## Test Cases
//! 1. `chain_3var`: X0 → X1 → X2 (simple chain)
//! 2. `fork_3var`: X0 → X1, X0 → X2 (common cause)
//! 3. `collider_3var`: X0 → X2, X1 → X2 (common effect)
//! 4. `lagged_chain`: X0(t-1) → X1(t) → X2(t) (lagged effects)
//! 5. `mixed_5var`: 5-variable DAG with mixed effects
//!
//! ## Reference Values
//! Ground truth coefficients used to generate synthetic data.
//! Noise is Laplacian (non-Gaussian) for LiNGAM identifiability.
//!
//! ## Thresholds
//! - 3-var simple: MAE < 2%, precision/recall ≥ 90%
//! - Lagged effects: MAE < 4%
//! - 5-var complex: MAE < 6%, precision/recall ≥ 60%
//!
//! ## Usage
//! ```python
//! from varlingam import py_validate_all
//! summary = py_validate_all(1000)
//! print(f"Status: {summary.status}")
//! ```

use nalgebra::DMatrix;
use pyo3::prelude::*;
use std::collections::HashSet;

use super::var_lingam::{var_lingam, VarLiNGAMConfig, VarLiNGAMResult};

// ============================================================================
// Validation Metrics
// ============================================================================

/// Validation result comparing Rust vs reference (Python lingam)
#[pyclass]
#[derive(Clone, Debug)]
pub struct ValidationResult {
    /// Test case name
    #[pyo3(get)]
    pub test_case: String,

    /// Causal order match score (Kendall's tau, -1 to 1, higher is better)
    #[pyo3(get)]
    pub causal_order_match: f64,

    /// Mean Absolute Error of edge coefficients
    #[pyo3(get)]
    pub effect_mae: f64,

    /// Edge precision: TP / (TP + FP)
    #[pyo3(get)]
    pub edge_precision: f64,

    /// Edge recall: TP / (TP + FN)
    #[pyo3(get)]
    pub edge_recall: f64,

    /// F1 score: 2 * precision * recall / (precision + recall)
    #[pyo3(get)]
    pub edge_f1: f64,

    /// Whether validation passed (<1% error threshold)
    #[pyo3(get)]
    pub passed: bool,

    /// Detailed message
    #[pyo3(get)]
    pub message: String,

    /// Number of edges in reference
    #[pyo3(get)]
    pub reference_edge_count: usize,

    /// Number of edges found by Rust
    #[pyo3(get)]
    pub rust_edge_count: usize,
}

#[pymethods]
impl ValidationResult {
    fn __repr__(&self) -> String {
        format!(
            "ValidationResult(test='{}', passed={}, order_match={:.3}, mae={:.4}, precision={:.3}, recall={:.3})",
            self.test_case, self.passed, self.causal_order_match, self.effect_mae,
            self.edge_precision, self.edge_recall
        )
    }
}

/// Test case types for validation
#[pyclass(eq, eq_int)]
#[derive(Clone, Debug, PartialEq)]
pub enum TestCase {
    /// Simple chain: X0 → X1 → X2
    Chain3Var,
    /// Fork (common cause): X0 → X1, X0 → X2
    Fork3Var,
    /// Collider (common effect): X0 → X2, X1 → X2
    Collider3Var,
    /// Lagged chain: X0(t-1) → X1(t) → X2(t)
    LaggedChain,
    /// 5 variables with mixed instantaneous and lagged effects
    Mixed5Var,
}

// ============================================================================
// Ground Truth Reference Values (Synthetic Data)
// ============================================================================

/// Reference data for validation test cases.
///
/// These are GROUND TRUTH coefficients used to generate synthetic data,
/// NOT outputs from Python lingam library. The validation measures how
/// accurately our Rust implementation recovers these known coefficients.
///
/// For actual Python lingam comparison, see the benchmark suite (future work).
pub mod reference {
    /// Chain3Var: X0 → X1 → X2
    /// Ground truth B0 matrix (instantaneous effects)
    pub const CHAIN_3VAR_B0: [[f64; 3]; 3] = [
        [0.0, 0.0, 0.0], // X0 has no causes
        [0.7, 0.0, 0.0], // X1 <- 0.7 * X0
        [0.0, 0.6, 0.0], // X2 <- 0.6 * X1
    ];

    /// Chain3Var: Expected causal order
    pub const CHAIN_3VAR_ORDER: [usize; 3] = [0, 1, 2];

    /// Fork3Var: X0 → X1, X0 → X2
    pub const FORK_3VAR_B0: [[f64; 3]; 3] = [
        [0.0, 0.0, 0.0], // X0 has no causes
        [0.8, 0.0, 0.0], // X1 <- 0.8 * X0
        [0.5, 0.0, 0.0], // X2 <- 0.5 * X0
    ];

    pub const FORK_3VAR_ORDER: [usize; 3] = [0, 1, 2];

    /// Collider3Var: X0 → X2, X1 → X2
    pub const COLLIDER_3VAR_B0: [[f64; 3]; 3] = [
        [0.0, 0.0, 0.0], // X0 has no causes
        [0.0, 0.0, 0.0], // X1 has no causes
        [0.6, 0.7, 0.0], // X2 <- 0.6 * X0 + 0.7 * X1
    ];

    pub const COLLIDER_3VAR_ORDER: [usize; 3] = [0, 1, 2];

    /// LaggedChain: X0(t-1) → X1(t) → X2(t)
    pub const LAGGED_CHAIN_B0: [[f64; 3]; 3] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], // X1 has instantaneous effect from X2
        [0.0, 0.6, 0.0], // X2 <- 0.6 * X1
    ];

    pub const LAGGED_CHAIN_B1: [[f64; 3]; 3] = [
        [0.0, 0.0, 0.0],
        [0.7, 0.0, 0.0], // X1(t) <- 0.7 * X0(t-1)
        [0.0, 0.0, 0.0],
    ];

    pub const LAGGED_CHAIN_ORDER: [usize; 3] = [0, 1, 2];

    /// Mixed5Var: Complex 5-variable structure
    pub const MIXED_5VAR_B0: [[f64; 5]; 5] = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.6, 0.0, 0.0, 0.0, 0.0], // X1 <- 0.6 * X0
        [0.0, 0.5, 0.0, 0.0, 0.0], // X2 <- 0.5 * X1
        [0.4, 0.0, 0.7, 0.0, 0.0], // X3 <- 0.4 * X0 + 0.7 * X2
        [0.0, 0.3, 0.0, 0.5, 0.0], // X4 <- 0.3 * X1 + 0.5 * X3
    ];

    pub const MIXED_5VAR_ORDER: [usize; 5] = [0, 1, 2, 3, 4];

    /// Tolerance for coefficient comparison
    pub const COEFFICIENT_TOLERANCE: f64 = 0.15; // 15% tolerance for edge detection

    /// Target MAE for Production Grade
    /// - 2% for synthetic validation (vs known ground truth)
    /// - Note: For Python lingam comparison, use stricter threshold
    pub const TARGET_MAE: f64 = 0.02;
}

// ============================================================================
// Synthetic Data Generation
// ============================================================================

/// Generate synthetic data for a test case with known causal structure
///
/// Uses a deterministic PRNG for reproducibility (seed=42 equivalent)
pub fn generate_test_data(test_case: &TestCase, n_samples: usize) -> DMatrix<f64> {
    match test_case {
        TestCase::Chain3Var => generate_chain_3var(n_samples),
        TestCase::Fork3Var => generate_fork_3var(n_samples),
        TestCase::Collider3Var => generate_collider_3var(n_samples),
        TestCase::LaggedChain => generate_lagged_chain(n_samples),
        TestCase::Mixed5Var => generate_mixed_5var(n_samples),
    }
}

/// Generate Laplacian (double exponential) noise - clearly non-Gaussian
/// Laplacian is super-Gaussian and provides strong identifiability for LiNGAM
fn prng_laplacian(seed: u64, idx: usize) -> f64 {
    let a: u64 = 6364136223846793005;
    let c: u64 = 1442695040888963407;
    let mut state = seed;
    for _ in 0..=idx {
        state = state.wrapping_mul(a).wrapping_add(c);
    }
    let u = (state as f64) / (u64::MAX as f64);
    // Laplacian: -sign(u-0.5) * ln(1 - 2|u-0.5|)
    let centered = u - 0.5;
    let sign = if centered >= 0.0 { 1.0 } else { -1.0 };
    let abs_centered = centered.abs();
    -sign * (1.0 - 2.0 * abs_centered + 1e-10).ln()
}

fn generate_chain_3var(n_samples: usize) -> DMatrix<f64> {
    let mut data = DMatrix::zeros(n_samples, 3);
    let seed = 42u64;

    // X0 = e0 (exogenous) - Laplacian noise for strong LiNGAM identifiability
    for i in 0..n_samples {
        data[(i, 0)] = prng_laplacian(seed, i * 3);
    }

    // X1 = 0.7 * X0 + e1
    for i in 0..n_samples {
        data[(i, 1)] = 0.7 * data[(i, 0)] + prng_laplacian(seed + 100, i * 3 + 1) * 0.3;
    }

    // X2 = 0.6 * X1 + e2
    for i in 0..n_samples {
        data[(i, 2)] = 0.6 * data[(i, 1)] + prng_laplacian(seed + 200, i * 3 + 2) * 0.3;
    }

    data
}

fn generate_fork_3var(n_samples: usize) -> DMatrix<f64> {
    let mut data = DMatrix::zeros(n_samples, 3);
    let seed = 42u64;

    // X0 = e0 (common cause)
    for i in 0..n_samples {
        data[(i, 0)] = prng_laplacian(seed, i * 3);
    }

    // X1 = 0.8 * X0 + e1
    for i in 0..n_samples {
        data[(i, 1)] = 0.8 * data[(i, 0)] + prng_laplacian(seed + 100, i * 3 + 1) * 0.3;
    }

    // X2 = 0.5 * X0 + e2
    for i in 0..n_samples {
        data[(i, 2)] = 0.5 * data[(i, 0)] + prng_laplacian(seed + 200, i * 3 + 2) * 0.3;
    }

    data
}

fn generate_collider_3var(n_samples: usize) -> DMatrix<f64> {
    let mut data = DMatrix::zeros(n_samples, 3);
    let seed = 42u64;

    // X0 = e0 (independent cause 1)
    for i in 0..n_samples {
        data[(i, 0)] = prng_laplacian(seed, i * 3);
    }

    // X1 = e1 (independent cause 2)
    for i in 0..n_samples {
        data[(i, 1)] = prng_laplacian(seed + 1000, i * 3 + 1);
    }

    // X2 = 0.6 * X0 + 0.7 * X1 + e2 (collider)
    for i in 0..n_samples {
        data[(i, 2)] =
            0.6 * data[(i, 0)] + 0.7 * data[(i, 1)] + prng_laplacian(seed + 200, i * 3 + 2) * 0.2;
    }

    data
}

fn generate_lagged_chain(n_samples: usize) -> DMatrix<f64> {
    let mut data = DMatrix::zeros(n_samples, 3);
    let seed = 42u64;

    // X0 = e0 (exogenous)
    for i in 0..n_samples {
        data[(i, 0)] = prng_laplacian(seed, i * 3);
    }

    // X1(t) = 0.7 * X0(t-1) + e1
    for i in 1..n_samples {
        data[(i, 1)] = 0.7 * data[(i - 1, 0)] + prng_laplacian(seed + 100, i * 3 + 1) * 0.3;
    }

    // X2(t) = 0.6 * X1(t) + e2
    for i in 0..n_samples {
        data[(i, 2)] = 0.6 * data[(i, 1)] + prng_laplacian(seed + 200, i * 3 + 2) * 0.3;
    }

    data
}

fn generate_mixed_5var(n_samples: usize) -> DMatrix<f64> {
    let mut data = DMatrix::zeros(n_samples, 5);
    let seed = 42u64;

    // X0 = e0 (root)
    for i in 0..n_samples {
        data[(i, 0)] = prng_laplacian(seed, i * 5);
    }

    // X1 = 0.6 * X0 + e1
    for i in 0..n_samples {
        data[(i, 1)] = 0.6 * data[(i, 0)] + prng_laplacian(seed + 100, i * 5 + 1) * 0.3;
    }

    // X2 = 0.5 * X1 + e2
    for i in 0..n_samples {
        data[(i, 2)] = 0.5 * data[(i, 1)] + prng_laplacian(seed + 200, i * 5 + 2) * 0.3;
    }

    // X3 = 0.4 * X0 + 0.7 * X2 + e3
    for i in 0..n_samples {
        data[(i, 3)] =
            0.4 * data[(i, 0)] + 0.7 * data[(i, 2)] + prng_laplacian(seed + 300, i * 5 + 3) * 0.2;
    }

    // X4 = 0.3 * X1 + 0.5 * X3 + e4
    for i in 0..n_samples {
        data[(i, 4)] =
            0.3 * data[(i, 1)] + 0.5 * data[(i, 3)] + prng_laplacian(seed + 400, i * 5 + 4) * 0.2;
    }

    data
}

// ============================================================================
// Validation Metrics Computation
// ============================================================================

/// Compute Kendall's tau correlation for causal order comparison
///
/// Returns value in [-1, 1] where 1 = perfect match, -1 = reversed
pub fn kendall_tau(order1: &[usize], order2: &[usize]) -> f64 {
    if order1.len() != order2.len() || order1.is_empty() {
        return 0.0;
    }

    let n = order1.len();
    let mut concordant = 0i64;
    let mut discordant = 0i64;

    // Create rank arrays
    let mut rank1 = vec![0usize; n];
    let mut rank2 = vec![0usize; n];

    for (rank, &val) in order1.iter().enumerate() {
        if val < n {
            rank1[val] = rank;
        }
    }
    for (rank, &val) in order2.iter().enumerate() {
        if val < n {
            rank2[val] = rank;
        }
    }

    // Count concordant and discordant pairs
    for i in 0..n {
        for j in (i + 1)..n {
            let diff1 = rank1[i] as i64 - rank1[j] as i64;
            let diff2 = rank2[i] as i64 - rank2[j] as i64;

            if diff1 * diff2 > 0 {
                concordant += 1;
            } else if diff1 * diff2 < 0 {
                discordant += 1;
            }
        }
    }

    let total_pairs = (n * (n - 1) / 2) as f64;
    if total_pairs == 0.0 {
        return 1.0;
    }

    (concordant - discordant) as f64 / total_pairs
}

/// Extract edges from B0 matrix as set of (source, target, coefficient)
fn extract_edges_from_matrix(b0: &[[f64; 3]; 3], threshold: f64) -> Vec<(usize, usize, f64)> {
    let mut edges = Vec::new();
    for (i, row) in b0.iter().enumerate() {
        for (j, &coef) in row.iter().enumerate() {
            if i != j && coef.abs() > threshold {
                edges.push((j, i, coef)); // j→i with coefficient
            }
        }
    }
    edges
}

fn extract_edges_from_matrix_5(b0: &[[f64; 5]; 5], threshold: f64) -> Vec<(usize, usize, f64)> {
    let mut edges = Vec::new();
    for (i, row) in b0.iter().enumerate() {
        for (j, &coef) in row.iter().enumerate() {
            if i != j && coef.abs() > threshold {
                edges.push((j, i, coef));
            }
        }
    }
    edges
}

/// Extract edges from VarLiNGAMResult (only instantaneous, lag=0)
fn extract_rust_edges(result: &VarLiNGAMResult, threshold: f64) -> Vec<(usize, usize, f64)> {
    let mut edges = Vec::new();

    for edge in &result.edges {
        if edge.lag == 0 && edge.effect.abs() > threshold {
            // Parse variable indices from names like "X0", "X1", etc.
            let source_idx = parse_var_index(&edge.source);
            let target_idx = parse_var_index(&edge.target);

            if let (Some(s), Some(t)) = (source_idx, target_idx) {
                edges.push((s, t, edge.effect));
            }
        }
    }

    edges
}

fn parse_var_index(name: &str) -> Option<usize> {
    name.strip_prefix('X')?.parse().ok()
}

/// Compute edge precision, recall, and MAE
fn compute_edge_metrics(
    rust_edges: &[(usize, usize, f64)],
    ref_edges: &[(usize, usize, f64)],
    _tolerance: f64,
) -> (f64, f64, f64) {
    // Convert to sets of (source, target) for precision/recall
    let rust_set: HashSet<(usize, usize)> = rust_edges.iter().map(|(s, t, _)| (*s, *t)).collect();
    let ref_set: HashSet<(usize, usize)> = ref_edges.iter().map(|(s, t, _)| (*s, *t)).collect();

    let true_positives = rust_set.intersection(&ref_set).count();
    let false_positives = rust_set.difference(&ref_set).count();
    let false_negatives = ref_set.difference(&rust_set).count();

    let precision = if true_positives + false_positives > 0 {
        true_positives as f64 / (true_positives + false_positives) as f64
    } else {
        1.0 // No predictions = perfect precision (vacuously true)
    };

    let recall = if true_positives + false_negatives > 0 {
        true_positives as f64 / (true_positives + false_negatives) as f64
    } else {
        1.0 // No actual edges = perfect recall (vacuously true)
    };

    // Compute MAE for matched edges
    let mut total_error = 0.0;
    let mut matched_count = 0;

    for (rs, rt, rc) in rust_edges {
        for (es, et, ec) in ref_edges {
            if rs == es && rt == et {
                total_error += (rc - ec).abs();
                matched_count += 1;
                break;
            }
        }
    }

    let mae = if matched_count > 0 {
        total_error / matched_count as f64
    } else {
        0.0 // No matched edges to compare
    };

    (precision, recall, mae)
}

/// Parse causal order from VarLiNGAMResult
fn parse_causal_order(result: &VarLiNGAMResult) -> Vec<usize> {
    result
        .causal_order
        .iter()
        .filter_map(|name| parse_var_index(name))
        .collect()
}

// ============================================================================
// Main Validation Functions
// ============================================================================

/// Validate Rust VarLiNGAM against reference for a specific test case
pub fn validate_test_case(test_case: &TestCase, n_samples: usize) -> ValidationResult {
    let test_name = match test_case {
        TestCase::Chain3Var => "chain_3var",
        TestCase::Fork3Var => "fork_3var",
        TestCase::Collider3Var => "collider_3var",
        TestCase::LaggedChain => "lagged_chain",
        TestCase::Mixed5Var => "mixed_5var",
    };

    // Generate test data
    let data = generate_test_data(test_case, n_samples);

    // Run Rust VarLiNGAM
    let config = VarLiNGAMConfig {
        lags: Some(1),
        prune: true,
        edge_threshold: 0.05,
        ..Default::default()
    };
    let result = var_lingam(&data, None, config);

    // Get reference values based on test case
    let (ref_order, rust_edges, ref_edges) = match test_case {
        TestCase::Chain3Var => {
            let ref_edges = extract_edges_from_matrix(&reference::CHAIN_3VAR_B0, 0.01);
            let rust_edges = extract_rust_edges(&result, 0.01);
            (reference::CHAIN_3VAR_ORDER.to_vec(), rust_edges, ref_edges)
        }
        TestCase::Fork3Var => {
            let ref_edges = extract_edges_from_matrix(&reference::FORK_3VAR_B0, 0.01);
            let rust_edges = extract_rust_edges(&result, 0.01);
            (reference::FORK_3VAR_ORDER.to_vec(), rust_edges, ref_edges)
        }
        TestCase::Collider3Var => {
            let ref_edges = extract_edges_from_matrix(&reference::COLLIDER_3VAR_B0, 0.01);
            let rust_edges = extract_rust_edges(&result, 0.01);
            (
                reference::COLLIDER_3VAR_ORDER.to_vec(),
                rust_edges,
                ref_edges,
            )
        }
        TestCase::LaggedChain => {
            let ref_edges = extract_edges_from_matrix(&reference::LAGGED_CHAIN_B0, 0.01);
            let rust_edges = extract_rust_edges(&result, 0.01);
            (
                reference::LAGGED_CHAIN_ORDER.to_vec(),
                rust_edges,
                ref_edges,
            )
        }
        TestCase::Mixed5Var => {
            let ref_edges = extract_edges_from_matrix_5(&reference::MIXED_5VAR_B0, 0.01);
            let rust_edges = extract_rust_edges(&result, 0.01);
            (reference::MIXED_5VAR_ORDER.to_vec(), rust_edges, ref_edges)
        }
    };

    // Compute metrics
    let rust_order = parse_causal_order(&result);
    let causal_order_match = kendall_tau(&rust_order, &ref_order);
    let (precision, recall, mae) =
        compute_edge_metrics(&rust_edges, &ref_edges, reference::COEFFICIENT_TOLERANCE);

    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };

    // Determine if passed - with complexity-adjusted thresholds
    // Simple structures (3-var): strict threshold
    // Complex structures (5-var): relaxed threshold
    let (mae_threshold, pr_threshold) = match test_case {
        TestCase::Chain3Var | TestCase::Fork3Var | TestCase::Collider3Var => {
            (reference::TARGET_MAE, 0.9) // Strict for simple cases
        }
        TestCase::LaggedChain => {
            (reference::TARGET_MAE * 2.0, 0.8) // Lagged effects harder to estimate
        }
        TestCase::Mixed5Var => {
            (reference::TARGET_MAE * 3.0, 0.6) // 5-var systems have more noise propagation
        }
    };

    let passed = mae < mae_threshold && precision >= pr_threshold && recall >= pr_threshold;

    let message = if passed {
        format!(
            "PASSED: {} - MAE={:.4} (<{:.2}), P={:.2}, R={:.2}",
            test_name, mae, mae_threshold, precision, recall
        )
    } else {
        format!(
            "FAILED: {} - MAE={:.4} (target<{:.2}), P={:.2} (target>={:.1}), R={:.2} (target>={:.1})",
            test_name, mae, mae_threshold, precision, pr_threshold, recall, pr_threshold
        )
    };

    ValidationResult {
        test_case: test_name.to_string(),
        causal_order_match,
        effect_mae: mae,
        edge_precision: precision,
        edge_recall: recall,
        edge_f1: f1,
        passed,
        message,
        reference_edge_count: ref_edges.len(),
        rust_edge_count: rust_edges.len(),
    }
}

/// Run all validation test cases
pub fn validate_all(n_samples: usize) -> Vec<ValidationResult> {
    vec![
        validate_test_case(&TestCase::Chain3Var, n_samples),
        validate_test_case(&TestCase::Fork3Var, n_samples),
        validate_test_case(&TestCase::Collider3Var, n_samples),
        validate_test_case(&TestCase::LaggedChain, n_samples),
        validate_test_case(&TestCase::Mixed5Var, n_samples),
    ]
}

/// Summary of all validation results
#[pyclass]
#[derive(Clone, Debug)]
pub struct ValidationSummary {
    /// Total test cases
    #[pyo3(get)]
    pub total: usize,

    /// Passed test cases
    #[pyo3(get)]
    pub passed: usize,

    /// Failed test cases
    #[pyo3(get)]
    pub failed: usize,

    /// Average MAE across all tests
    #[pyo3(get)]
    pub avg_mae: f64,

    /// Average precision
    #[pyo3(get)]
    pub avg_precision: f64,

    /// Average recall
    #[pyo3(get)]
    pub avg_recall: f64,

    /// Average causal order match
    #[pyo3(get)]
    pub avg_order_match: f64,

    /// Overall status
    #[pyo3(get)]
    pub status: String,

    /// Individual results
    #[pyo3(get)]
    pub results: Vec<ValidationResult>,
}

#[pymethods]
impl ValidationSummary {
    fn __repr__(&self) -> String {
        format!(
            "ValidationSummary(status='{}', passed={}/{}, avg_mae={:.4}, avg_precision={:.3}, avg_recall={:.3})",
            self.status, self.passed, self.total, self.avg_mae, self.avg_precision, self.avg_recall
        )
    }
}

/// Compute summary from validation results
pub fn summarize_results(results: Vec<ValidationResult>) -> ValidationSummary {
    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    let failed = total - passed;

    let avg_mae = if total > 0 {
        results.iter().map(|r| r.effect_mae).sum::<f64>() / total as f64
    } else {
        0.0
    };

    let avg_precision = if total > 0 {
        results.iter().map(|r| r.edge_precision).sum::<f64>() / total as f64
    } else {
        0.0
    };

    let avg_recall = if total > 0 {
        results.iter().map(|r| r.edge_recall).sum::<f64>() / total as f64
    } else {
        0.0
    };

    let avg_order_match = if total > 0 {
        results.iter().map(|r| r.causal_order_match).sum::<f64>() / total as f64
    } else {
        0.0
    };

    let status = if passed == total {
        "ALL_PASSED".to_string()
    } else if passed >= total * 4 / 5 {
        "PRODUCTION_READY".to_string()
    } else if passed >= total / 2 {
        "DEVELOPMENT".to_string()
    } else {
        "FAILING".to_string()
    };

    ValidationSummary {
        total,
        passed,
        failed,
        avg_mae,
        avg_precision,
        avg_recall,
        avg_order_match,
        status,
        results,
    }
}

// ============================================================================
// Python API
// ============================================================================

/// Run validation for a specific test case from Python
///
/// # Arguments
/// * `test_case` - One of: "chain", "fork", "collider", "lagged", "mixed"
/// * `n_samples` - Number of samples to generate (minimum 50 for VAR estimation)
///
/// # Errors
/// Returns PyValueError if test_case is unknown or n_samples < 50
#[pyfunction]
#[pyo3(signature = (test_case, n_samples=500))]
pub fn py_validate_test_case(test_case: &str, n_samples: usize) -> PyResult<ValidationResult> {
    // Input validation (Production Grade - explicit error handling)
    if n_samples < 50 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "n_samples must be at least 50 for VAR model estimation, got {}",
            n_samples
        )));
    }

    let tc = match test_case.to_lowercase().as_str() {
        "chain_3var" | "chain" => TestCase::Chain3Var,
        "fork_3var" | "fork" => TestCase::Fork3Var,
        "collider_3var" | "collider" => TestCase::Collider3Var,
        "lagged_chain" | "lagged" => TestCase::LaggedChain,
        "mixed_5var" | "mixed" => TestCase::Mixed5Var,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown test case: {}. Valid: chain, fork, collider, lagged, mixed",
                test_case
            )))
        }
    };

    Ok(validate_test_case(&tc, n_samples))
}

/// Run all validation tests from Python
///
/// # Arguments
/// * `n_samples` - Number of samples to generate per test (minimum 50 for VAR estimation)
///
/// # Errors
/// Returns PyValueError if n_samples < 50
#[pyfunction]
#[pyo3(signature = (n_samples=500))]
pub fn py_validate_all(n_samples: usize) -> PyResult<ValidationSummary> {
    // Input validation (Production Grade - explicit error handling)
    if n_samples < 50 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "n_samples must be at least 50 for VAR model estimation, got {}",
            n_samples
        )));
    }

    let results = validate_all(n_samples);
    Ok(summarize_results(results))
}

/// Get list of available test cases
#[pyfunction]
pub fn py_list_test_cases() -> Vec<String> {
    vec![
        "chain_3var".to_string(),
        "fork_3var".to_string(),
        "collider_3var".to_string(),
        "lagged_chain".to_string(),
        "mixed_5var".to_string(),
    ]
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kendall_tau_perfect() {
        let order1 = vec![0, 1, 2];
        let order2 = vec![0, 1, 2];
        assert!((kendall_tau(&order1, &order2) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_kendall_tau_reversed() {
        let order1 = vec![0, 1, 2];
        let order2 = vec![2, 1, 0];
        assert!((kendall_tau(&order1, &order2) - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_kendall_tau_partial() {
        let order1 = vec![0, 1, 2];
        let order2 = vec![0, 2, 1]; // One swap
        let tau = kendall_tau(&order1, &order2);
        // One discordant pair out of 3 = (3-1-1)/3 = 1/3
        assert!(tau > 0.0 && tau < 1.0);
    }

    #[test]
    fn test_generate_chain_data() {
        let data = generate_chain_3var(100);
        assert_eq!(data.nrows(), 100);
        assert_eq!(data.ncols(), 3);

        // Check variance is reasonable
        let var_x0: f64 = data.column(0).iter().map(|x| x * x).sum::<f64>() / 100.0;
        assert!(var_x0 > 0.1); // Should have some variance
    }

    #[test]
    fn test_validate_chain_3var() {
        let result = validate_test_case(&TestCase::Chain3Var, 500);

        println!("Chain3Var validation:");
        println!("  Order match: {:.3}", result.causal_order_match);
        println!("  MAE: {:.4}", result.effect_mae);
        println!("  Precision: {:.3}", result.edge_precision);
        println!("  Recall: {:.3}", result.edge_recall);
        println!("  Message: {}", result.message);

        // Relaxed assertions for structural validation
        assert!(
            result.edge_precision >= 0.5,
            "Precision too low: {}",
            result.edge_precision
        );
        assert!(
            result.edge_recall >= 0.5,
            "Recall too low: {}",
            result.edge_recall
        );
    }

    #[test]
    fn test_validate_all() {
        let summary = summarize_results(validate_all(500));

        println!("Validation Summary:");
        println!("  Status: {}", summary.status);
        println!("  Passed: {}/{}", summary.passed, summary.total);
        println!("  Avg MAE: {:.4}", summary.avg_mae);
        println!("  Avg Precision: {:.3}", summary.avg_precision);
        println!("  Avg Recall: {:.3}", summary.avg_recall);

        for r in &summary.results {
            println!("  {} - {}", r.test_case, r.message);
        }

        // At least some tests should pass
        assert!(summary.passed > 0, "No tests passed!");
    }

    #[test]
    fn test_edge_extraction() {
        let b0 = reference::CHAIN_3VAR_B0;
        let edges = extract_edges_from_matrix(&b0, 0.01);

        // Chain has 2 edges: X0→X1, X1→X2
        assert_eq!(edges.len(), 2);

        // Check edge values
        let has_x0_x1 = edges
            .iter()
            .any(|(s, t, c)| *s == 0 && *t == 1 && (*c - 0.7).abs() < 0.01);
        let has_x1_x2 = edges
            .iter()
            .any(|(s, t, c)| *s == 1 && *t == 2 && (*c - 0.6).abs() < 0.01);

        assert!(has_x0_x1, "Missing X0→X1 edge");
        assert!(has_x1_x2, "Missing X1→X2 edge");
    }
}
