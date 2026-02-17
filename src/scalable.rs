//! Scalable VarLiNGAM for 1000+ assets
//!
//! Implements chunking strategies and pre-filtering to handle large universes
//! that would be prohibitive for standard O(m³) causal discovery.
//!
//! ## Strategies
//! - Sector-based chunking: Analyze within sectors, then cross-sector
//! - Correlation pre-filtering: Reduce dimensionality by removing low-correlation pairs
//! - Hierarchical merging: Build causal graph incrementally
//!
//! ## Complexity
//! - Standard VarLiNGAM: O(m³ · n) for m assets, n samples
//! - Chunked VarLiNGAM: O(k · (m/k)³ · n) for k chunks → ~k² speedup

use nalgebra::DMatrix;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

use super::utils::covariance;
use super::var_lingam::{var_lingam, CausalEdge, VarLiNGAMConfig, VarLiNGAMResult};

/// Chunk strategy for scalable analysis
#[pyclass(eq, eq_int)]
#[derive(Clone, Debug, PartialEq)]
pub enum ChunkStrategy {
    /// Use provided sector/group assignments
    BySector,
    /// Cluster by correlation structure
    ByCorrelation,
    /// Hierarchical agglomerative chunking
    Hierarchical,
    /// Fixed-size random chunks
    FixedSize,
}

/// Merge strategy for combining chunk results
#[pyclass(eq, eq_int)]
#[derive(Clone, Debug, PartialEq)]
pub enum MergeStrategy {
    /// Direct union of edges from all chunks
    DirectUnion,
    /// Hierarchical refinement with cross-chunk validation
    HierarchicalRefinement,
    /// Consensus: only keep edges found in multiple analyses
    Consensus,
}

/// Configuration for scalable VarLiNGAM
#[pyclass]
#[derive(Clone, Debug)]
pub struct ScalableConfig {
    /// Maximum chunk size (assets per chunk)
    #[pyo3(get, set)]
    pub max_chunk_size: usize,
    /// Chunk strategy
    pub chunk_strategy: ChunkStrategy,
    /// Merge strategy
    pub merge_strategy: MergeStrategy,
    /// Correlation threshold for pre-filtering (0 = no filtering)
    #[pyo3(get, set)]
    pub correlation_threshold: f64,
    /// Whether to analyze cross-chunk relationships
    #[pyo3(get, set)]
    pub analyze_cross_chunk: bool,
    /// Number of "bridge" assets per chunk for cross-chunk analysis
    #[pyo3(get, set)]
    pub bridge_assets: usize,
    /// VarLiNGAM config for each chunk
    pub var_lingam_config: VarLiNGAMConfig,
}

impl Default for ScalableConfig {
    fn default() -> Self {
        ScalableConfig {
            max_chunk_size: 100,
            chunk_strategy: ChunkStrategy::ByCorrelation,
            merge_strategy: MergeStrategy::DirectUnion,
            correlation_threshold: 0.1,
            analyze_cross_chunk: true,
            bridge_assets: 5,
            var_lingam_config: VarLiNGAMConfig::default(),
        }
    }
}

/// Result from scalable VarLiNGAM
#[pyclass]
#[derive(Clone, Debug)]
pub struct ScalableResult {
    /// All discovered causal edges
    #[pyo3(get)]
    pub edges: Vec<CausalEdge>,
    /// Number of chunks used
    #[pyo3(get)]
    pub n_chunks: usize,
    /// Chunk assignments (variable index → chunk index)
    #[pyo3(get)]
    pub chunk_assignments: Vec<usize>,
    /// Per-chunk results
    pub chunk_results: Vec<VarLiNGAMResult>,
    /// Cross-chunk edges (if analyzed)
    #[pyo3(get)]
    pub cross_chunk_edges: Vec<CausalEdge>,
    /// Variables filtered out by correlation threshold
    #[pyo3(get)]
    pub filtered_variables: Vec<String>,
    /// Total processing time (seconds)
    #[pyo3(get)]
    pub processing_time_secs: f64,
}

#[pymethods]
impl ScalableResult {
    fn __repr__(&self) -> String {
        format!(
            "ScalableResult(edges={}, chunks={}, cross_chunk={}, filtered={})",
            self.edges.len(),
            self.n_chunks,
            self.cross_chunk_edges.len(),
            self.filtered_variables.len()
        )
    }

    /// Get significant edges only
    fn significant_edges(&self) -> Vec<CausalEdge> {
        self.edges
            .iter()
            .filter(|e| e.significant)
            .cloned()
            .collect()
    }

    /// Get edges grouped by chunk
    fn edges_by_chunk(&self) -> Vec<Vec<CausalEdge>> {
        self.chunk_results.iter().map(|r| r.edges.clone()).collect()
    }
}

/// Compute correlation matrix
fn compute_correlation_matrix(data: &DMatrix<f64>) -> DMatrix<f64> {
    let cov = covariance(data);
    let n = cov.nrows();
    let mut corr = DMatrix::zeros(n, n);

    for i in 0..n {
        let std_i = cov[(i, i)].sqrt();
        for j in 0..n {
            let std_j = cov[(j, j)].sqrt();
            if std_i > 1e-10 && std_j > 1e-10 {
                corr[(i, j)] = cov[(i, j)] / (std_i * std_j);
            }
        }
    }
    corr
}

/// Pre-filter variables by correlation
/// Returns indices of variables to keep
fn prefilter_by_correlation(data: &DMatrix<f64>, threshold: f64) -> (Vec<usize>, Vec<usize>) {
    let n = data.ncols();

    // Safety: never filter if threshold <= 0 or too few variables
    if threshold <= 0.0 || n <= 3 {
        return ((0..n).collect(), vec![]);
    }

    let corr = compute_correlation_matrix(data);

    // Keep variables that have at least one correlation above threshold (besides self)
    let mut keep = Vec::new();
    let mut filter = Vec::new();

    for i in 0..n {
        let has_strong_corr = (0..n)
            .filter(|&j| j != i)
            .any(|j| corr[(i, j)].abs() > threshold);

        if has_strong_corr {
            keep.push(i);
        } else {
            filter.push(i);
        }
    }

    // Safety: ensure we keep at least 3 variables for meaningful analysis
    if keep.len() < 3 {
        return ((0..n).collect(), vec![]);
    }

    (keep, filter)
}

/// Cluster variables by correlation structure
#[allow(clippy::needless_range_loop)] // chunk_idx used for both indexing and seed logic
fn cluster_by_correlation(data: &DMatrix<f64>, max_chunk_size: usize) -> Vec<Vec<usize>> {
    let corr = compute_correlation_matrix(data);
    let n = corr.nrows();

    if n <= max_chunk_size {
        return vec![(0..n).collect()];
    }

    // Simple greedy clustering: assign each variable to the chunk
    // with highest average correlation to existing members
    let n_chunks = n.div_ceil(max_chunk_size);
    let mut chunks: Vec<Vec<usize>> = vec![vec![]; n_chunks];
    let mut assigned = vec![false; n];

    // Start each chunk with the variable most different from others
    let mut remaining: Vec<usize> = (0..n).collect();

    for chunk_idx in 0..n_chunks {
        if remaining.is_empty() {
            break;
        }

        // Find the variable with lowest max correlation to already-chunked variables
        let seed_idx = if chunk_idx == 0 {
            0
        } else {
            remaining
                .iter()
                .min_by(|&&i, &&j| {
                    let max_corr_i: f64 = (0..n)
                        .filter(|&k| assigned[k])
                        .map(|k| corr[(i, k)].abs())
                        .fold(0.0, f64::max);
                    let max_corr_j: f64 = (0..n)
                        .filter(|&k| assigned[k])
                        .map(|k| corr[(j, k)].abs())
                        .fold(0.0, f64::max);
                    max_corr_i
                        .partial_cmp(&max_corr_j)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .copied()
                .unwrap_or(remaining[0])
        };

        let seed = remaining.iter().position(|&x| x == seed_idx).unwrap_or(0);
        let seed_var = remaining.remove(seed);
        chunks[chunk_idx].push(seed_var);
        assigned[seed_var] = true;

        // Add variables with highest correlation to current chunk
        while chunks[chunk_idx].len() < max_chunk_size && !remaining.is_empty() {
            let best_idx = remaining
                .iter()
                .enumerate()
                .max_by(|(_, &i), (_, &j)| {
                    let avg_corr_i: f64 = chunks[chunk_idx]
                        .iter()
                        .map(|&k| corr[(i, k)].abs())
                        .sum::<f64>()
                        / chunks[chunk_idx].len() as f64;
                    let avg_corr_j: f64 = chunks[chunk_idx]
                        .iter()
                        .map(|&k| corr[(j, k)].abs())
                        .sum::<f64>()
                        / chunks[chunk_idx].len() as f64;
                    avg_corr_i
                        .partial_cmp(&avg_corr_j)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(idx, _)| idx);

            if let Some(idx) = best_idx {
                let var = remaining.remove(idx);
                chunks[chunk_idx].push(var);
                assigned[var] = true;
            } else {
                break;
            }
        }
    }

    // Remove empty chunks
    chunks.into_iter().filter(|c| !c.is_empty()).collect()
}

/// Create chunks from sector assignments
fn chunk_by_sector(sector_assignments: &[usize], max_chunk_size: usize) -> Vec<Vec<usize>> {
    let mut sector_map: HashMap<usize, Vec<usize>> = HashMap::new();

    for (var_idx, &sector) in sector_assignments.iter().enumerate() {
        sector_map.entry(sector).or_default().push(var_idx);
    }

    // Split large sectors
    let mut chunks = Vec::new();
    for (_, mut vars) in sector_map {
        while vars.len() > max_chunk_size {
            let chunk: Vec<usize> = vars.drain(..max_chunk_size).collect();
            chunks.push(chunk);
        }
        if !vars.is_empty() {
            chunks.push(vars);
        }
    }

    chunks
}

/// Extract submatrix for a chunk
fn extract_chunk_data(data: &DMatrix<f64>, indices: &[usize]) -> DMatrix<f64> {
    let n_samples = data.nrows();
    let n_features = indices.len();
    let mut chunk_data = DMatrix::zeros(n_samples, n_features);

    for (new_idx, &old_idx) in indices.iter().enumerate() {
        for i in 0..n_samples {
            chunk_data[(i, new_idx)] = data[(i, old_idx)];
        }
    }

    chunk_data
}

/// Merge edges from multiple chunk results
fn merge_edges(
    chunk_results: &[VarLiNGAMResult],
    _chunks: &[Vec<usize>],
    _var_names: &[String],
    strategy: &MergeStrategy,
) -> Vec<CausalEdge> {
    match strategy {
        MergeStrategy::DirectUnion => {
            // Simple union of all edges
            chunk_results.iter().flat_map(|r| r.edges.clone()).collect()
        }
        MergeStrategy::Consensus => {
            // Only keep edges found in at least 2 analyses (for overlapping chunks)
            let mut edge_counts: HashMap<(String, String, usize), (CausalEdge, usize)> =
                HashMap::new();

            for result in chunk_results {
                for edge in &result.edges {
                    let key = (edge.source.clone(), edge.target.clone(), edge.lag);
                    edge_counts
                        .entry(key)
                        .and_modify(|(_, count)| *count += 1)
                        .or_insert((edge.clone(), 1));
                }
            }

            edge_counts
                .into_values()
                .filter(|(_, count)| *count >= 2)
                .map(|(edge, _)| edge)
                .collect()
        }
        MergeStrategy::HierarchicalRefinement => {
            // Direct union for now - could add refinement logic
            chunk_results.iter().flat_map(|r| r.edges.clone()).collect()
        }
    }
}

/// Analyze cross-chunk relationships
fn analyze_cross_chunk(
    data: &DMatrix<f64>,
    chunks: &[Vec<usize>],
    var_names: &[String],
    bridge_assets: usize,
    config: &VarLiNGAMConfig,
) -> Vec<CausalEdge> {
    if chunks.len() <= 1 || bridge_assets == 0 {
        return vec![];
    }

    let mut cross_edges = Vec::new();

    // For each pair of chunks, analyze bridge assets
    for i in 0..chunks.len() {
        for j in (i + 1)..chunks.len() {
            // Select bridge assets from each chunk (first n assets)
            let bridge_i: Vec<usize> = chunks[i].iter().take(bridge_assets).copied().collect();
            let bridge_j: Vec<usize> = chunks[j].iter().take(bridge_assets).copied().collect();

            if bridge_i.is_empty() || bridge_j.is_empty() {
                continue;
            }

            // Combine bridge assets
            let mut combined: Vec<usize> = bridge_i.clone();
            combined.extend(&bridge_j);

            // Extract data and run VarLiNGAM
            let combined_data = extract_chunk_data(data, &combined);
            let combined_names: Vec<String> =
                combined.iter().map(|&idx| var_names[idx].clone()).collect();

            let result = var_lingam(&combined_data, Some(combined_names), config.clone());

            // Keep only cross-chunk edges
            let chunk_i_names: HashSet<String> =
                bridge_i.iter().map(|&idx| var_names[idx].clone()).collect();
            let chunk_j_names: HashSet<String> =
                bridge_j.iter().map(|&idx| var_names[idx].clone()).collect();

            for edge in result.edges {
                let source_name = edge.source.split('(').next().unwrap_or(&edge.source);
                let is_cross = (chunk_i_names.contains(source_name)
                    && chunk_j_names.contains(&edge.target))
                    || (chunk_j_names.contains(source_name)
                        && chunk_i_names.contains(&edge.target));

                if is_cross {
                    cross_edges.push(edge);
                }
            }
        }
    }

    cross_edges
}

/// Main scalable VarLiNGAM function
pub fn var_lingam_scalable(
    data: &DMatrix<f64>,
    variable_names: Option<Vec<String>>,
    sector_assignments: Option<Vec<usize>>,
    config: ScalableConfig,
) -> ScalableResult {
    let start_time = std::time::Instant::now();
    let n_features = data.ncols();

    // Variable names
    let var_names: Vec<String> =
        variable_names.unwrap_or_else(|| (0..n_features).map(|i| format!("X{}", i)).collect());

    // Step 1: Pre-filter by correlation
    let (keep_indices, filter_indices) =
        prefilter_by_correlation(data, config.correlation_threshold);
    let filtered_variables: Vec<String> = filter_indices
        .iter()
        .map(|&i| var_names[i].clone())
        .collect();

    // Extract filtered data
    let filtered_data = if keep_indices.len() < n_features {
        extract_chunk_data(data, &keep_indices)
    } else {
        data.clone()
    };
    let filtered_names: Vec<String> = keep_indices.iter().map(|&i| var_names[i].clone()).collect();

    // Step 2: Create chunks
    let chunks = match &config.chunk_strategy {
        ChunkStrategy::BySector => {
            if let Some(ref sectors) = sector_assignments {
                // Filter sector assignments to kept indices
                let filtered_sectors: Vec<usize> = keep_indices
                    .iter()
                    .map(|&i| sectors.get(i).copied().unwrap_or(0))
                    .collect();
                chunk_by_sector(&filtered_sectors, config.max_chunk_size)
            } else {
                cluster_by_correlation(&filtered_data, config.max_chunk_size)
            }
        }
        ChunkStrategy::ByCorrelation => {
            cluster_by_correlation(&filtered_data, config.max_chunk_size)
        }
        ChunkStrategy::Hierarchical | ChunkStrategy::FixedSize => {
            // Simple fixed-size chunking
            let n = filtered_data.ncols();
            (0..n)
                .collect::<Vec<_>>()
                .chunks(config.max_chunk_size)
                .map(|c| c.to_vec())
                .collect()
        }
    };

    let n_chunks = chunks.len();

    // Create chunk assignments vector
    let mut chunk_assignments = vec![0; n_features];
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        for &var_idx in chunk {
            if var_idx < keep_indices.len() {
                let original_idx = keep_indices[var_idx];
                chunk_assignments[original_idx] = chunk_idx;
            }
        }
    }

    // Step 3: Run VarLiNGAM on each chunk in parallel
    let chunk_results: Vec<VarLiNGAMResult> = chunks
        .par_iter()
        .map(|chunk| {
            let chunk_data = extract_chunk_data(&filtered_data, chunk);
            let chunk_names: Vec<String> =
                chunk.iter().map(|&i| filtered_names[i].clone()).collect();
            var_lingam(
                &chunk_data,
                Some(chunk_names),
                config.var_lingam_config.clone(),
            )
        })
        .collect();

    // Step 4: Merge results
    let mut edges = merge_edges(
        &chunk_results,
        &chunks,
        &filtered_names,
        &config.merge_strategy,
    );

    // Step 5: Cross-chunk analysis
    let cross_chunk_edges = if config.analyze_cross_chunk {
        analyze_cross_chunk(
            &filtered_data,
            &chunks,
            &filtered_names,
            config.bridge_assets,
            &config.var_lingam_config,
        )
    } else {
        vec![]
    };

    // Add cross-chunk edges to main edges
    edges.extend(cross_chunk_edges.clone());

    // Sort edges by effect size
    edges.sort_by(|a, b| {
        let eff_a = if a.effect.abs().is_nan() {
            0.0
        } else {
            a.effect.abs()
        };
        let eff_b = if b.effect.abs().is_nan() {
            0.0
        } else {
            b.effect.abs()
        };
        eff_b
            .partial_cmp(&eff_a)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let processing_time_secs = start_time.elapsed().as_secs_f64();

    ScalableResult {
        edges,
        n_chunks,
        chunk_assignments,
        chunk_results,
        cross_chunk_edges,
        filtered_variables,
        processing_time_secs,
    }
}

/// Python-exposed scalable VarLiNGAM
#[pyfunction]
#[pyo3(signature = (data, variable_names=None, sector_assignments=None, max_chunk_size=100, correlation_threshold=0.1, lags=None, prune=true))]
pub fn fit_var_lingam_scalable(
    data: Vec<Vec<f64>>,
    variable_names: Option<Vec<String>>,
    sector_assignments: Option<Vec<usize>>,
    max_chunk_size: usize,
    correlation_threshold: f64,
    lags: Option<usize>,
    prune: bool,
) -> PyResult<ScalableResult> {
    let n_samples = data.len();
    if n_samples == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Data cannot be empty",
        ));
    }
    let n_features = data[0].len();

    // Flatten to matrix
    let flat: Vec<f64> = data.iter().flatten().copied().collect();
    let matrix = DMatrix::from_row_slice(n_samples, n_features, &flat);

    let config = ScalableConfig {
        max_chunk_size,
        correlation_threshold,
        var_lingam_config: VarLiNGAMConfig {
            lags,
            prune,
            ..Default::default()
        },
        ..Default::default()
    };

    let result = var_lingam_scalable(&matrix, variable_names, sector_assignments, config);

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scalable_small_data() {
        let n = 100;
        let m = 10;
        let mut data = DMatrix::zeros(n, m);

        for i in 0..n {
            for j in 0..m {
                data[(i, j)] = ((i * j) as f64 * 0.1).sin();
            }
        }

        let config = ScalableConfig {
            max_chunk_size: 5,
            ..Default::default()
        };

        let result = var_lingam_scalable(&data, None, None, config);

        assert!(result.n_chunks >= 2);
        println!("Chunks: {}, Edges: {}", result.n_chunks, result.edges.len());
    }

    #[test]
    fn test_correlation_clustering() {
        let n = 50;
        let m = 20;
        let data = DMatrix::from_fn(n, m, |i, j| ((i + j) as f64 * 0.1).sin());

        let chunks = cluster_by_correlation(&data, 5);

        assert!(!chunks.is_empty());
        let total_vars: usize = chunks.iter().map(|c| c.len()).sum();
        assert_eq!(total_vars, m);
    }
}
