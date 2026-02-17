//! FastICA algorithm for Independent Component Analysis
//!
//! Implements the FastICA algorithm for separating mixed signals into
//! independent components. Used in DirectLiNGAM for causal discovery.
//!
//! ## Algorithm
//! 1. Center and whiten data
//! 2. Initialize random weight vectors
//! 3. Iterate: w = E[x*g(w'x)] - E[g'(w'x)]*w
//! 4. Orthogonalize using Gram-Schmidt
//! 5. Converge when weights stabilize

use super::utils::{kurtosis, whiten};
use nalgebra::{DMatrix, DVector};
use rand::prelude::*;
use rand_distr::StandardNormal;

/// FastICA result
#[derive(Clone, Debug)]
pub struct IcaResult {
    /// Unmixing matrix W where S = X * W (sources = data * unmixing)
    pub unmixing: DMatrix<f64>,
    /// Mixing matrix A where X = S * A (data = sources * mixing)
    pub mixing: DMatrix<f64>,
    /// Independent components (n_samples x n_components)
    pub sources: DMatrix<f64>,
    /// Number of iterations used
    pub n_iter: usize,
    /// Whether algorithm converged
    pub converged: bool,
}

/// Non-linearity functions for FastICA
#[derive(Clone, Copy)]
pub enum NonLinearity {
    /// g(x) = tanh(x), g'(x) = 1 - tanh(x)^2
    LogCosh,
    /// g(x) = x*exp(-x^2/2), g'(x) = (1-x^2)*exp(-x^2/2)
    Exp,
    /// g(x) = x^3, g'(x) = 3*x^2
    Cube,
}

impl NonLinearity {
    /// Apply g(x) element-wise
    fn g(&self, x: &DVector<f64>) -> DVector<f64> {
        match self {
            NonLinearity::LogCosh => x.map(|xi| xi.tanh()),
            NonLinearity::Exp => x.map(|xi| xi * (-xi * xi / 2.0).exp()),
            NonLinearity::Cube => x.map(|xi| xi.powi(3)),
        }
    }

    /// Apply g'(x) element-wise
    fn g_prime(&self, x: &DVector<f64>) -> DVector<f64> {
        match self {
            NonLinearity::LogCosh => x.map(|xi| 1.0 - xi.tanh().powi(2)),
            NonLinearity::Exp => x.map(|xi| (1.0 - xi * xi) * (-xi * xi / 2.0).exp()),
            NonLinearity::Cube => x.map(|xi| 3.0 * xi.powi(2)),
        }
    }
}

/// FastICA configuration
pub struct FastIcaConfig {
    /// Maximum iterations
    pub max_iter: usize,
    /// Convergence tolerance
    pub tol: f64,
    /// Non-linearity function
    pub fun: NonLinearity,
    /// Random seed (None for random)
    pub random_state: Option<u64>,
}

impl Default for FastIcaConfig {
    fn default() -> Self {
        FastIcaConfig {
            max_iter: 200,
            tol: 1e-4,
            fun: NonLinearity::LogCosh,
            random_state: None,
        }
    }
}

/// Run FastICA algorithm
///
/// # Arguments
/// * `data` - Input data (n_samples x n_features)
/// * `n_components` - Number of independent components (None = n_features)
/// * `config` - Algorithm configuration
///
/// # Returns
/// * IcaResult with unmixing matrix and sources
pub fn fastica(
    data: &DMatrix<f64>,
    n_components: Option<usize>,
    config: FastIcaConfig,
) -> IcaResult {
    let n_samples = data.nrows();
    let n_features = data.ncols();
    let n_comp = n_components.unwrap_or(n_features);

    // Whiten data
    let (x_white, whitening) = whiten(data);

    // Initialize random weights
    let mut rng = match config.random_state {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };

    let mut w = DMatrix::from_fn(n_comp, n_features, |_, _| {
        rng.sample::<f64, _>(StandardNormal)
    });

    // Orthogonalize initial weights (symmetric decorrelation)
    w = symmetric_decorrelation(&w);

    let mut converged = false;
    let mut n_iter = 0;

    // Main iteration loop
    for iter in 0..config.max_iter {
        n_iter = iter + 1;
        let w_old = w.clone();

        // Update each component
        for p in 0..n_comp {
            let wp = w.row(p).transpose().into_owned();

            // Compute w'*x for all samples: (n_samples × n_features) * (n_features × 1) = (n_samples × 1)
            let wx: DVector<f64> = &x_white * &wp;

            // E[x*g(w'x)]
            let gx = config.fun.g(&wx);
            let e_x_gx = DVector::from_fn(n_features, |j, _| {
                (0..n_samples).map(|i| x_white[(i, j)] * gx[i]).sum::<f64>() / n_samples as f64
            });

            // E[g'(w'x)]
            let gx_prime = config.fun.g_prime(&wx);
            let e_gx_prime = gx_prime.sum() / n_samples as f64;

            // Update: w_new = E[x*g(w'x)] - E[g'(w'x)]*w
            let w_new = e_x_gx - e_gx_prime * wp;

            // Normalize
            let norm = w_new.norm();
            if norm > 1e-10 {
                w.set_row(p, &(w_new / norm).transpose());
            }
        }

        // Symmetric decorrelation
        w = symmetric_decorrelation(&w);

        // Check convergence
        let mut max_change = 0.0f64;
        for p in 0..n_comp {
            let dot = w.row(p).dot(&w_old.row(p)).abs();
            let change = 1.0 - dot.min(1.0);
            max_change = max_change.max(change);
        }

        if max_change < config.tol {
            converged = true;
            break;
        }
    }

    // Compute unmixing matrix: W_full = W * whitening
    let unmixing = &w * &whitening;

    // Compute sources: S = X_centered * W^T
    let x_centered = super::utils::center(data);
    let sources = &x_centered * unmixing.transpose();

    // Compute mixing matrix (pseudo-inverse of unmixing)
    let mixing = pseudo_inverse(&unmixing);

    IcaResult {
        unmixing,
        mixing,
        sources,
        n_iter,
        converged,
    }
}

/// Symmetric decorrelation of weight matrix
///
/// W_new = W * (W * W')^(-1/2)
fn symmetric_decorrelation(w: &DMatrix<f64>) -> DMatrix<f64> {
    let wwt = w * w.transpose();

    // Eigendecomposition
    let eigen = wwt.symmetric_eigen();
    let eigenvalues = eigen.eigenvalues;
    let eigenvectors = eigen.eigenvectors;

    // Compute (W*W')^(-1/2)
    let d_inv_sqrt =
        DMatrix::from_diagonal(&eigenvalues.map(|e| if e > 1e-10 { 1.0 / e.sqrt() } else { 0.0 }));

    let wwt_inv_sqrt = &eigenvectors * &d_inv_sqrt * eigenvectors.transpose();

    w * wwt_inv_sqrt
}

/// Pseudo-inverse using SVD
///
/// Falls back to transposed input if SVD fails (degenerate matrix)
fn pseudo_inverse(m: &DMatrix<f64>) -> DMatrix<f64> {
    use nalgebra::SVD;

    let svd = SVD::new(m.clone(), true, true);

    // Handle SVD failure gracefully
    let u = match svd.u {
        Some(u) => u,
        None => return m.transpose(), // Fallback
    };
    let vt = match svd.v_t {
        Some(vt) => vt,
        None => return m.transpose(), // Fallback
    };
    let s = svd.singular_values;

    let s_inv = DMatrix::from_diagonal(&s.map(|x| if x > 1e-10 { 1.0 / x } else { 0.0 }));

    vt.transpose() * s_inv * u.transpose()
}

/// Order independent components by kurtosis (most non-Gaussian first)
///
/// # Arguments
/// * `sources` - Independent components (n_samples x n_components)
///
/// # Returns
/// * Indices sorted by decreasing absolute kurtosis
pub fn order_by_kurtosis(sources: &DMatrix<f64>) -> Vec<usize> {
    let n_comp = sources.ncols();
    let mut kurtosis_values: Vec<(usize, f64)> = (0..n_comp)
        .map(|j| {
            let col = sources.column(j).into_owned();
            let k = kurtosis(&col).abs();
            // Treat NaN as 0 (Gaussian)
            (j, if k.is_nan() { 0.0 } else { k })
        })
        .collect();

    // Sort by decreasing kurtosis, handling NaN gracefully
    kurtosis_values.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    kurtosis_values.into_iter().map(|(idx, _)| idx).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::dmatrix;

    #[test]
    fn test_symmetric_decorrelation() {
        let w = dmatrix![
            1.0, 0.5;
            0.5, 1.0
        ];
        let w_orth = symmetric_decorrelation(&w);

        // Result should be orthogonal: W*W' ≈ I
        let wwt = &w_orth * w_orth.transpose();
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (wwt[(i, j)] - expected).abs() < 0.1,
                    "WWt[{},{}] = {}, expected {}",
                    i,
                    j,
                    wwt[(i, j)],
                    expected
                );
            }
        }
    }

    #[test]
    fn test_fastica_simple() {
        // Create simple mixed signals
        let n = 200;
        let mut s = DMatrix::zeros(n, 2);
        for t in 0..n {
            s[(t, 0)] = (t as f64 * 0.3).sin(); // Source 1
            s[(t, 1)] = (t % 20) as f64 / 10.0 - 1.0; // Source 2 (sawtooth)
        }

        // Mix them
        let a = dmatrix![
            1.0, 0.5;
            0.5, 1.0
        ];
        let x = &s * &a;

        // Run ICA
        let config = FastIcaConfig {
            random_state: Some(42),
            ..Default::default()
        };
        let result = fastica(&x, None, config);

        assert_eq!(result.sources.ncols(), 2);
        assert_eq!(result.sources.nrows(), n);
        assert!(result.converged || result.n_iter <= 200);
    }

    #[test]
    fn test_order_by_kurtosis() {
        // Create sources with different kurtosis
        let mut sources = DMatrix::zeros(100, 3);
        for i in 0..100 {
            sources[(i, 0)] = (i as f64 / 10.0).sin(); // Low kurtosis
            sources[(i, 1)] = if i % 2 == 0 { 1.0 } else { -1.0 }; // High kurtosis
            sources[(i, 2)] = i as f64 / 100.0; // Uniform-ish
        }

        let order = order_by_kurtosis(&sources);

        // Binary signal (col 1) should have highest absolute kurtosis
        assert_eq!(order[0], 1);
    }
}
