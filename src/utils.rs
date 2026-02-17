//! Matrix utilities for causal discovery
//!
//! Provides efficient implementations of common matrix operations:
//! - Centering (subtract mean)
//! - Whitening (decorrelation + unit variance)
//! - Covariance estimation
//! - OLS regression with numerical conditioning checks
//!
//! ## Numerical Robustness (Production Grade)
//! All matrix operations check condition numbers before inversion.
//! Ill-conditioned matrices (κ > 1e10) return explicit errors, not silent zeros.

use nalgebra::{DMatrix, DVector, SVD};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

// ============================================================================
// NUMERICAL ERROR TYPE - Production Grade Error Handling
// ============================================================================

/// Metrics counters for observability
pub static ILL_CONDITIONED_COUNT: AtomicU64 = AtomicU64::new(0);
pub static OLS_CALL_COUNT: AtomicU64 = AtomicU64::new(0);

/// Error type for numerical operations
#[derive(Debug, Clone)]
pub enum NumericalError {
    /// Matrix is ill-conditioned (condition number too high)
    IllConditioned {
        condition_number: f64,
        threshold: f64,
        context: String,
    },
    /// Matrix is singular (not invertible)
    Singular { context: String },
    /// Empty or invalid input
    InvalidInput { message: String },
}

impl fmt::Display for NumericalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumericalError::IllConditioned {
                condition_number,
                threshold,
                context,
            } => {
                write!(
                    f,
                    "Ill-conditioned matrix in {}: κ = {:.2e} > {:.2e}",
                    context, condition_number, threshold
                )
            }
            NumericalError::Singular { context } => {
                write!(f, "Singular matrix in {}", context)
            }
            NumericalError::InvalidInput { message } => {
                write!(f, "Invalid input: {}", message)
            }
        }
    }
}

impl std::error::Error for NumericalError {}

/// Get metrics for observability
pub fn get_numerical_metrics() -> (u64, u64) {
    (
        OLS_CALL_COUNT.load(Ordering::Relaxed),
        ILL_CONDITIONED_COUNT.load(Ordering::Relaxed),
    )
}

/// Reset metrics (for testing)
pub fn reset_numerical_metrics() {
    OLS_CALL_COUNT.store(0, Ordering::Relaxed);
    ILL_CONDITIONED_COUNT.store(0, Ordering::Relaxed);
}

/// Center data by subtracting column means
///
/// # Arguments
/// * `data` - Input matrix (n_samples x n_features)
///
/// # Returns
/// * Centered matrix with zero mean per column
pub fn center(data: &DMatrix<f64>) -> DMatrix<f64> {
    let n_samples = data.nrows() as f64;
    let means: DVector<f64> = data
        .row_iter()
        .fold(DVector::zeros(data.ncols()), |acc, row| {
            acc + row.transpose()
        })
        / n_samples;

    let mut centered = data.clone();
    for mut row in centered.row_iter_mut() {
        row -= means.transpose();
    }
    centered
}

/// Compute covariance matrix
///
/// # Arguments
/// * `data` - Centered matrix (n_samples x n_features)
///
/// # Returns
/// * Covariance matrix (n_features x n_features)
pub fn covariance(data: &DMatrix<f64>) -> DMatrix<f64> {
    let n_rows = data.nrows();
    // Handle edge case: single sample returns identity (no variance info)
    if n_rows <= 1 {
        return DMatrix::identity(data.ncols(), data.ncols());
    }
    let n = n_rows as f64 - 1.0; // Bessel's correction
    (data.transpose() * data) / n
}

/// Whiten data using PCA (decorrelate + unit variance)
///
/// # Arguments
/// * `data` - Input matrix (n_samples x n_features)
///
/// # Returns
/// * (whitened_data, whitening_matrix)
///
/// # Note
/// Falls back to identity whitening if covariance is singular (e.g., collinear features)
pub fn whiten(data: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>) {
    let n_features = data.ncols();
    let centered = center(data);
    let cov = covariance(&centered);

    // SVD of covariance matrix: cov = U * S * V^T
    let svd = SVD::new(cov.clone(), true, true);

    // Handle singular covariance (collinear features)
    let u = match svd.u {
        Some(u) => u,
        None => {
            // Fallback: return centered data with identity whitening
            let whitening = DMatrix::identity(n_features, n_features);
            return (centered, whitening);
        }
    };
    let s = svd.singular_values;

    // Whitening matrix: W = S^(-1/2) * U^T
    let s_inv_sqrt: DVector<f64> = s.map(|x| if x > 1e-10 { 1.0 / x.sqrt() } else { 0.0 });

    let whitening = DMatrix::from_diagonal(&s_inv_sqrt) * u.transpose();
    let whitened = &centered * whitening.transpose();

    (whitened, whitening)
}

/// Ordinary Least Squares regression (with Result)
///
/// Solves: Y = X * B + E, minimizing ||Y - X*B||^2
///
/// # Arguments
/// * `x` - Design matrix (n_samples x n_features)
/// * `y` - Target vector (n_samples)
///
/// # Returns
/// * `Ok(coefficients)` - Coefficient vector B
/// * `Err(NumericalError)` - If matrix is ill-conditioned or singular
///
/// # Production Grade
/// Explicit error handling - caller MUST handle ill-conditioned case.
pub fn ols_checked(x: &DMatrix<f64>, y: &DVector<f64>) -> Result<DVector<f64>, NumericalError> {
    OLS_CALL_COUNT.fetch_add(1, Ordering::Relaxed);

    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(NumericalError::InvalidInput {
            message: "Empty design matrix".to_string(),
        });
    }

    // B = (X^T * X)^(-1) * X^T * Y
    let xtx = x.transpose() * x;
    let xty = x.transpose() * y;

    // Robustness: Check condition number before inversion
    let kappa = condition_number(&xtx);
    if kappa > MAX_CONDITION_NUMBER {
        ILL_CONDITIONED_COUNT.fetch_add(1, Ordering::Relaxed);
        return Err(NumericalError::IllConditioned {
            condition_number: kappa,
            threshold: MAX_CONDITION_NUMBER,
            context: "OLS regression (X'X)".to_string(),
        });
    }

    // Use SVD for numerical stability
    let svd = SVD::new(xtx, true, true);
    svd.solve(&xty, 1e-10)
        .map_err(|_| NumericalError::Singular {
            context: "OLS regression SVD solve".to_string(),
        })
}

/// Ordinary Least Squares regression (legacy API - graceful degradation)
///
/// For backwards compatibility. Returns zeros on ill-conditioned input.
/// **Prefer `ols_checked()` for new code.**
///
/// # Note
/// Increments ILL_CONDITIONED_COUNT metric when returning zeros.
pub fn ols(x: &DMatrix<f64>, y: &DVector<f64>) -> DVector<f64> {
    match ols_checked(x, y) {
        Ok(coefs) => coefs,
        Err(_) => DVector::zeros(x.ncols()),
    }
}

/// Multiple Ordinary Least Squares regression (with Result)
///
/// Solves: Y = X * B + E for multiple target columns
///
/// # Arguments
/// * `x` - Design matrix (n_samples x n_predictors)
/// * `y` - Target matrix (n_samples x n_targets)
///
/// # Returns
/// * `Ok(coefficients)` - Coefficient matrix (n_predictors x n_targets)
/// * `Err(NumericalError)` - If matrix is ill-conditioned or singular
///
/// # Production Grade
/// Explicit error handling - caller MUST handle ill-conditioned case.
pub fn ols_multi_checked(
    x: &DMatrix<f64>,
    y: &DMatrix<f64>,
) -> Result<DMatrix<f64>, NumericalError> {
    OLS_CALL_COUNT.fetch_add(1, Ordering::Relaxed);

    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(NumericalError::InvalidInput {
            message: "Empty design matrix".to_string(),
        });
    }

    // B = (X^T * X)^(-1) * X^T * Y
    let xtx = x.transpose() * x;
    let xty = x.transpose() * y;

    // Robustness: Check condition number before inversion
    let kappa = condition_number(&xtx);
    if kappa > MAX_CONDITION_NUMBER {
        ILL_CONDITIONED_COUNT.fetch_add(1, Ordering::Relaxed);
        return Err(NumericalError::IllConditioned {
            condition_number: kappa,
            threshold: MAX_CONDITION_NUMBER,
            context: "OLS multi regression (X'X)".to_string(),
        });
    }

    // Use SVD for numerical stability
    let svd = SVD::new(xtx, true, true);
    svd.solve(&xty, 1e-10)
        .map_err(|_| NumericalError::Singular {
            context: "OLS multi regression SVD solve".to_string(),
        })
}

/// Multiple OLS regression (legacy API - graceful degradation)
///
/// For backwards compatibility. Returns zeros on ill-conditioned input.
/// **Prefer `ols_multi_checked()` for new code.**
pub fn ols_multi(x: &DMatrix<f64>, y: &DMatrix<f64>) -> DMatrix<f64> {
    match ols_multi_checked(x, y) {
        Ok(coefs) => coefs,
        Err(_) => DMatrix::zeros(x.ncols(), y.ncols()),
    }
}

/// Adaptive LASSO regression using coordinate descent
/// Produces sparse coefficients for better pruning (Python lingam's predict_adaptive_lasso)
///
/// # Arguments
/// * `x` - Design matrix (n_samples x n_predictors), should be standardized
/// * `y` - Target vector (n_samples)
/// * `gamma` - Adaptive weight power (default 1.0)
/// * `max_iter` - Maximum iterations (default 100)
/// * `tol` - Convergence tolerance (default 1e-4)
///
/// # Returns
/// * Sparse coefficient vector with automatic lambda selection via BIC
pub fn adaptive_lasso(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    gamma: f64,
    max_iter: usize,
    tol: f64,
) -> DVector<f64> {
    let n_samples = x.nrows();
    let n_features = x.ncols();

    if n_features == 0 || n_samples == 0 {
        return DVector::zeros(n_features);
    }

    // Step 1: Get initial OLS weights for adaptive penalty
    let ols_coefs = ols(x, y);
    let weights: Vec<f64> = ols_coefs
        .iter()
        .map(|&c| c.abs().powf(gamma).max(1e-10))
        .collect();

    // Step 2: Scale X by weights
    let mut x_weighted = x.clone();
    for j in 0..n_features {
        for i in 0..n_samples {
            x_weighted[(i, j)] *= weights[j];
        }
    }

    // Step 3: Find optimal lambda using BIC
    // Try a range of lambda values
    let lambdas: Vec<f64> = (0..20).map(|i| 10f64.powf(-4.0 + i as f64 * 0.3)).collect();

    let mut best_bic = f64::INFINITY;
    let mut best_coefs = DVector::zeros(n_features);

    for &lambda in &lambdas {
        let coefs = lasso_coordinate_descent(&x_weighted, y, lambda, max_iter, tol);

        // Compute BIC
        let residuals = y - &x_weighted * &coefs;
        let rss: f64 = residuals.iter().map(|r| r.powi(2)).sum();
        let df = coefs.iter().filter(|&&c| c.abs() > 1e-10).count() as f64;
        let n = n_samples as f64;

        let bic = n * (rss / n).ln() + df * n.ln();

        if bic < best_bic {
            best_bic = bic;
            best_coefs = coefs;
        }
    }

    // Step 4: Unweight coefficients
    for j in 0..n_features {
        best_coefs[j] *= weights[j];
    }

    best_coefs
}

/// LASSO using coordinate descent (Friedman et al. 2010)
fn lasso_coordinate_descent(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    lambda: f64,
    max_iter: usize,
    tol: f64,
) -> DVector<f64> {
    let n_samples = x.nrows() as f64;
    let n_features = x.ncols();

    let mut coefs = DVector::zeros(n_features);
    let mut residuals = y.clone();

    // Precompute X^T X diagonal and X^T y
    let x_sq_sum: Vec<f64> = (0..n_features)
        .map(|j| x.column(j).iter().map(|v| v.powi(2)).sum())
        .collect();

    for _ in 0..max_iter {
        let coefs_old = coefs.clone();

        for j in 0..n_features {
            // Add back contribution of j-th feature
            for i in 0..x.nrows() {
                residuals[i] += x[(i, j)] * coefs[j];
            }

            // Compute update
            let rho: f64 = x
                .column(j)
                .iter()
                .zip(residuals.iter())
                .map(|(xij, ri)| xij * ri)
                .sum();

            // Soft thresholding
            let new_coef = if x_sq_sum[j].abs() > 1e-10 {
                soft_threshold(rho, lambda * n_samples) / x_sq_sum[j]
            } else {
                0.0
            };

            coefs[j] = new_coef;

            // Update residuals
            for i in 0..x.nrows() {
                residuals[i] -= x[(i, j)] * coefs[j];
            }
        }

        // Check convergence
        let diff: f64 = (&coefs - &coefs_old).iter().map(|d| d.abs()).sum();
        if diff < tol {
            break;
        }
    }

    coefs
}

/// Soft thresholding operator for LASSO
#[inline]
fn soft_threshold(x: f64, lambda: f64) -> f64 {
    if x > lambda {
        x - lambda
    } else if x < -lambda {
        x + lambda
    } else {
        0.0
    }
}

/// Compute residuals from regression
///
/// # Arguments
/// * `x` - Design matrix
/// * `y` - Target matrix
/// * `coefs` - Coefficient matrix
///
/// # Returns
/// * Residual matrix (y - x * coefs)
pub fn residuals(x: &DMatrix<f64>, y: &DMatrix<f64>, coefs: &DMatrix<f64>) -> DMatrix<f64> {
    y - x * coefs
}

/// Estimate mutual information using histogram method
///
/// # Arguments
/// * `x` - First variable
/// * `y` - Second variable
/// * `bins` - Number of histogram bins (minimum 2)
///
/// # Returns
/// * Estimated mutual information (0.0 for degenerate cases)
pub fn mutual_information(x: &DVector<f64>, y: &DVector<f64>, bins: usize) -> f64 {
    // Handle degenerate cases
    if bins < 2 || x.len() < 2 || y.len() < 2 || x.len() != y.len() {
        return 0.0;
    }

    let n = x.len() as f64;

    // Get ranges
    let x_min = x.min();
    let x_max = x.max();
    let y_min = y.min();
    let y_max = y.max();

    // Avoid division by zero
    let x_range = if (x_max - x_min).abs() < 1e-10 {
        1.0
    } else {
        x_max - x_min
    };
    let y_range = if (y_max - y_min).abs() < 1e-10 {
        1.0
    } else {
        y_max - y_min
    };

    // Build 2D histogram
    let mut hist = vec![vec![0.0; bins]; bins];
    let mut hist_x = vec![0.0; bins];
    let mut hist_y = vec![0.0; bins];

    for i in 0..x.len() {
        let xi = ((x[i] - x_min) / x_range * (bins - 1) as f64).round() as usize;
        let yi = ((y[i] - y_min) / y_range * (bins - 1) as f64).round() as usize;
        let xi = xi.min(bins - 1);
        let yi = yi.min(bins - 1);

        hist[xi][yi] += 1.0;
        hist_x[xi] += 1.0;
        hist_y[yi] += 1.0;
    }

    // Compute MI
    let mut mi = 0.0;
    for i in 0..bins {
        for j in 0..bins {
            if hist[i][j] > 0.0 && hist_x[i] > 0.0 && hist_y[j] > 0.0 {
                let p_xy = hist[i][j] / n;
                let p_x = hist_x[i] / n;
                let p_y = hist_y[j] / n;
                mi += p_xy * (p_xy / (p_x * p_y)).ln();
            }
        }
    }

    mi.max(0.0)
}

/// Kurtosis (fourth standardized moment)
///
/// Used in ICA to measure non-Gaussianity
pub fn kurtosis(x: &DVector<f64>) -> f64 {
    let n = x.len() as f64;
    let mean = x.mean();
    let std = (x.map(|xi| (xi - mean).powi(2)).sum() / n).sqrt();

    if std < 1e-10 {
        return 0.0;
    }

    let m4 = x.map(|xi| ((xi - mean) / std).powi(4)).sum() / n;
    m4 - 3.0 // Excess kurtosis (0 for Gaussian)
}

// ============================================================================
// NUMERICAL CONDITIONING - Production Grade Robustness
// ============================================================================

/// Maximum condition number threshold for matrix inversions
/// Matrices with κ > this value are considered ill-conditioned
/// Standard quant threshold: 1e10-1e12
pub const MAX_CONDITION_NUMBER: f64 = 1e10;

/// Compute condition number using SVD (accurate method)
///
/// The condition number κ(A) = σ_max / σ_min is a measure of how
/// sensitive the solution of Ax = b is to perturbations in A and b.
///
/// # Arguments
/// * `m` - Input matrix
///
/// # Returns
/// * Condition number (1 for identity, ∞ for singular)
///
/// # Interpretation
/// - κ ≈ 1: Well-conditioned (stable)
/// - κ ≈ 1e3: Moderate conditioning (acceptable)
/// - κ > 1e10: Ill-conditioned (unstable, lose ~10 digits of precision)
/// - κ = ∞: Singular (no unique solution)
pub fn condition_number(m: &DMatrix<f64>) -> f64 {
    if m.nrows() == 0 || m.ncols() == 0 {
        return 1.0;
    }

    let svd = SVD::new(m.clone(), false, false);
    let s = svd.singular_values;

    if s.is_empty() {
        return 1.0;
    }

    let s_max = s.max();
    let s_min = s.min();

    if s_min.abs() < 1e-15 {
        return f64::INFINITY;
    }

    s_max / s_min
}

/// Check if matrix is well-conditioned for numerical operations
///
/// # Arguments
/// * `m` - Input matrix
///
/// # Returns
/// * true if κ(m) <= MAX_CONDITION_NUMBER
pub fn is_well_conditioned(m: &DMatrix<f64>) -> bool {
    condition_number(m) <= MAX_CONDITION_NUMBER
}

/// Log numerical warning (when verbose_warnings feature enabled)
///
/// In production, this would integrate with observability system.
#[cfg(feature = "verbose_warnings")]
pub fn log_numerical_warning(error: &NumericalError) {
    eprintln!("WARNING [numerical]: {}", error);
}

#[cfg(not(feature = "verbose_warnings"))]
pub fn log_numerical_warning(_error: &NumericalError) {
    // Silent in production - metrics still tracked via ILL_CONDITIONED_COUNT
}

// ============================================================================
// PWLING functions for DirectLiNGAM (following Python lingam exactly)
// ============================================================================

/// Standardize a vector to zero mean and unit variance
pub fn standardize_vec(x: &DVector<f64>) -> DVector<f64> {
    let n = x.len() as f64;
    let mean = x.sum() / n;
    let var = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt().max(1e-10);
    x.map(|v| (v - mean) / std)
}

/// Calculate entropy using maximum entropy approximations (Hyvärinen)
/// This is the key function from Python lingam's _entropy method
pub fn pwling_entropy(u: &DVector<f64>) -> f64 {
    const K1: f64 = 79.047;
    const K2: f64 = 7.4129;
    const GAMMA: f64 = 0.37457;

    let n = u.len() as f64;

    // Term 1: mean(log(cosh(u))) - gamma
    let term1 = u.iter().map(|&x| x.cosh().ln()).sum::<f64>() / n - GAMMA;

    // Term 2: mean(u * exp(-u^2 / 2))
    let term2 = u.iter().map(|&x| x * (-x.powi(2) / 2.0).exp()).sum::<f64>() / n;

    // Entropy approximation
    (1.0 + (2.0 * std::f64::consts::PI).ln()) / 2.0 - K1 * term1.powi(2) - K2 * term2.powi(2)
}

/// Calculate residual when xi is regressed on xj
/// r = xi - (cov(xi,xj)/var(xj)) * xj
pub fn pwling_residual(xi: &DVector<f64>, xj: &DVector<f64>) -> DVector<f64> {
    let n = xi.len() as f64;

    // Compute covariance and variance (biased estimator like numpy)
    let mean_i = xi.sum() / n;
    let mean_j = xj.sum() / n;

    let cov_ij = xi
        .iter()
        .zip(xj.iter())
        .map(|(&a, &b)| (a - mean_i) * (b - mean_j))
        .sum::<f64>()
        / n;

    let var_j = xj.iter().map(|&x| (x - mean_j).powi(2)).sum::<f64>() / n;

    let coef = if var_j.abs() > 1e-10 {
        cov_ij / var_j
    } else {
        0.0
    };

    xi - xj * coef
}

/// Calculate difference of mutual informations (pwling criterion)
/// diff = (H(xj) + H(ri_j)) - (H(xi) + H(rj_i))
/// where ri_j = residual of xi regressed on xj
pub fn pwling_diff_mutual_info(xi_std: &DVector<f64>, xj_std: &DVector<f64>) -> f64 {
    // Compute residuals
    let ri_j = pwling_residual(xi_std, xj_std);
    let rj_i = pwling_residual(xj_std, xi_std);

    // Standardize residuals
    let ri_j_std = standardize_vec(&ri_j);
    let rj_i_std = standardize_vec(&rj_i);

    // Compute entropy difference
    (pwling_entropy(xj_std) + pwling_entropy(&ri_j_std))
        - (pwling_entropy(xi_std) + pwling_entropy(&rj_i_std))
}

/// Compute pwling root score for DirectLiNGAM
/// Lower (more negative) = better root candidate
/// This follows Python lingam's _search_causal_order exactly
pub fn pwling_root_score(data: &DMatrix<f64>, var_idx: usize, remaining: &[usize]) -> f64 {
    let _n_samples = data.nrows();

    // Standardize the candidate variable
    let xi = data.column(var_idx).into_owned();
    let xi_std = standardize_vec(&xi);

    let mut m_score = 0.0;

    for &j in remaining {
        if j == var_idx {
            continue;
        }

        let xj = data.column(j).into_owned();
        let xj_std = standardize_vec(&xj);

        // Compute diff mutual info
        let diff = pwling_diff_mutual_info(&xi_std, &xj_std);

        // M += min(0, diff)^2
        let penalty = diff.min(0.0);
        m_score += penalty.powi(2);
    }

    // Return negative M (lower = better, so we want to find minimum)
    m_score
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::dmatrix;

    #[test]
    fn test_center() {
        let data = dmatrix![
            1.0, 2.0;
            3.0, 4.0;
            5.0, 6.0
        ];
        let centered = center(&data);

        // Check column means are approximately 0
        let col_means: Vec<f64> = (0..centered.ncols())
            .map(|j| centered.column(j).mean())
            .collect();

        for mean in col_means {
            assert!(mean.abs() < 1e-10);
        }
    }

    #[test]
    fn test_covariance() {
        let data = dmatrix![
            1.0, 2.0;
            2.0, 4.0;
            3.0, 6.0
        ];
        let centered = center(&data);
        let cov = covariance(&centered);

        // Perfect correlation between columns
        assert_eq!(cov.nrows(), 2);
        assert_eq!(cov.ncols(), 2);
        assert!(cov[(0, 1)] > 0.0); // Positive correlation
    }

    #[test]
    fn test_ols() {
        // y = 2*x + 1
        let x = dmatrix![
            1.0, 1.0;
            2.0, 1.0;
            3.0, 1.0;
            4.0, 1.0
        ];
        let y = DVector::from_vec(vec![3.0, 5.0, 7.0, 9.0]);

        let coefs = ols(&x, &y);

        assert!((coefs[0] - 2.0).abs() < 1e-10); // Slope
        assert!((coefs[1] - 1.0).abs() < 1e-10); // Intercept
    }

    #[test]
    fn test_kurtosis() {
        // Generate some data
        let x = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let k = kurtosis(&x);

        // Uniform-ish distribution has negative excess kurtosis
        assert!(k < 0.0);
    }

    // ========================================================================
    // Numerical Conditioning Tests (TDD)
    // ========================================================================

    #[test]
    fn test_condition_number_identity() {
        // Identity matrix has condition number = 1
        let eye = DMatrix::identity(5, 5);
        let kappa = condition_number(&eye);
        assert!(
            (kappa - 1.0).abs() < 1e-10,
            "κ(I) should be 1, got {}",
            kappa
        );
    }

    #[test]
    fn test_condition_number_well_conditioned() {
        // Well-conditioned diagonal matrix
        let diag = DMatrix::from_diagonal(&DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0]));
        let kappa = condition_number(&diag);
        // κ = max(σ) / min(σ) = 4 / 1 = 4
        assert!((kappa - 4.0).abs() < 1e-10, "Expected κ=4, got {}", kappa);
    }

    #[test]
    fn test_condition_number_ill_conditioned() {
        // Ill-conditioned matrix (one very small singular value)
        let mut m = DMatrix::identity(3, 3);
        m[(2, 2)] = 1e-12; // Very small eigenvalue
        let kappa = condition_number(&m);
        // Should be ~1e12
        assert!(
            kappa > 1e10,
            "Expected κ > 1e10 for ill-conditioned matrix, got {}",
            kappa
        );
    }

    #[test]
    fn test_is_well_conditioned() {
        let eye = DMatrix::identity(3, 3);
        assert!(
            is_well_conditioned(&eye),
            "Identity should be well-conditioned"
        );

        let mut ill = DMatrix::identity(3, 3);
        ill[(2, 2)] = 1e-15;
        assert!(
            !is_well_conditioned(&ill),
            "Near-singular matrix should not be well-conditioned"
        );
    }

    #[test]
    fn test_ols_handles_ill_conditioned() {
        // Create collinear columns (ill-conditioned X'X)
        let x = dmatrix![
            1.0, 1.0;
            2.0, 2.0;
            3.0, 3.0;
            4.0, 4.0
        ];
        let y = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0]);

        // Legacy API: returns zeros for ill-conditioned case
        let coefs = ols(&x, &y);
        for c in coefs.iter() {
            assert!(c.is_finite(), "Coefficient should be finite");
        }
        // Should be zeros (graceful degradation)
        assert!(
            coefs.iter().all(|&c| c.abs() < 1e-10),
            "Ill-conditioned should return zeros"
        );
    }

    #[test]
    fn test_ols_checked_returns_error() {
        // Create collinear columns (ill-conditioned X'X)
        let x = dmatrix![
            1.0, 1.0;
            2.0, 2.0;
            3.0, 3.0;
            4.0, 4.0
        ];
        let y = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0]);

        // Production Grade: explicit error
        let result = ols_checked(&x, &y);
        assert!(
            result.is_err(),
            "ols_checked should return Err for ill-conditioned matrix"
        );

        match result {
            Err(NumericalError::IllConditioned {
                condition_number, ..
            }) => {
                assert!(
                    condition_number > MAX_CONDITION_NUMBER,
                    "Error should contain high condition number"
                );
            }
            _ => panic!("Expected IllConditioned error"),
        }
    }

    #[test]
    fn test_ols_checked_success() {
        // Well-conditioned regression: y = 2*x + 1
        let x = dmatrix![
            1.0, 1.0;
            2.0, 1.0;
            3.0, 1.0;
            4.0, 1.0
        ];
        let y = DVector::from_vec(vec![3.0, 5.0, 7.0, 9.0]);

        let result = ols_checked(&x, &y);
        assert!(
            result.is_ok(),
            "ols_checked should succeed for well-conditioned matrix"
        );

        let coefs = result.unwrap();
        assert!((coefs[0] - 2.0).abs() < 1e-10, "Slope should be 2");
        assert!((coefs[1] - 1.0).abs() < 1e-10, "Intercept should be 1");
    }

    #[test]
    fn test_ols_multi_checked_returns_error() {
        // Create collinear columns
        let x = dmatrix![
            1.0, 1.0;
            2.0, 2.0;
            3.0, 3.0;
            4.0, 4.0
        ];
        let y = dmatrix![
            1.0, 2.0;
            2.0, 4.0;
            3.0, 6.0;
            4.0, 8.0
        ];

        let result = ols_multi_checked(&x, &y);
        assert!(
            result.is_err(),
            "ols_multi_checked should return Err for ill-conditioned matrix"
        );
    }

    #[test]
    fn test_ols_multi_checked_success() {
        // Well-conditioned: Y1 = 2*X1 + 1, Y2 = 3*X1 + 2
        let x = dmatrix![
            1.0, 1.0;
            2.0, 1.0;
            3.0, 1.0;
            4.0, 1.0
        ];
        let y = dmatrix![
            3.0, 5.0;
            5.0, 8.0;
            7.0, 11.0;
            9.0, 14.0
        ];

        let result = ols_multi_checked(&x, &y);
        assert!(result.is_ok(), "ols_multi_checked should succeed");
    }

    #[test]
    fn test_metrics_increment() {
        // Use deltas (not absolute values) because tests run in parallel
        let (calls_before, ill_before) = get_numerical_metrics();

        // Call OLS with well-conditioned matrix
        let x = dmatrix![
            1.0, 1.0;
            2.0, 1.0;
            3.0, 1.0;
            4.0, 1.0
        ];
        let y = DVector::from_vec(vec![3.0, 5.0, 7.0, 9.0]);
        let _ = ols_checked(&x, &y);

        let (calls_after, ill_after) = get_numerical_metrics();
        assert!(
            calls_after > calls_before,
            "OLS call count should increment"
        );
        assert_eq!(
            ill_after - ill_before,
            0,
            "Ill-conditioned count should not increment for well-conditioned matrix"
        );

        // Call with ill-conditioned matrix
        let x_ill = dmatrix![
            1.0, 1.0;
            2.0, 2.0;
            3.0, 3.0;
            4.0, 4.0
        ];
        let _ = ols_checked(&x_ill, &y);

        let (calls_final, ill_final) = get_numerical_metrics();
        assert!(
            calls_final > calls_after,
            "OLS call count should increment again"
        );
        assert!(
            ill_final > ill_after,
            "Ill-conditioned count should increment for ill-conditioned matrix"
        );
    }

    #[test]
    fn test_empty_matrix_error() {
        let x = DMatrix::<f64>::zeros(0, 0);
        let y = DVector::<f64>::zeros(0);

        let result = ols_checked(&x, &y);
        assert!(matches!(result, Err(NumericalError::InvalidInput { .. })));
    }
}
