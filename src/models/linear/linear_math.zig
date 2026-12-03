//! Shared low-level numerical helpers for row-major linear models.

const std = @import("std");

/// Dot product for two equal-length slices.
pub fn dot(left: []const f64, right: []const f64) f64 {
    var value: f64 = 0;
    for (left, right) |a, b| value += a * b;
    return value;
}

/// Numerically stable logistic sigmoid.
pub fn stableSigmoid(value: f64) f64 {
    if (value >= 0) return 1.0 / (1.0 + @exp(-value));
    const exponential = @exp(value);
    return exponential / (1.0 + exponential);
}

/// Proximal operator for an L1 coefficient penalty.
pub fn softThreshold(value: f64, threshold: f64) f64 {
    if (value > threshold) return value - threshold;
    if (value < -threshold) return value + threshold;
    return 0;
}

/// One penalty-aware SGD parameter update shared by linear objectives.
/// The L1 proximal term and L2 gradient term are supplied by the caller as rates.
pub fn proximalSgdUpdate(
    parameter: f64,
    gradient: f64,
    learning_rate: f64,
    l1_rate: f64,
    l2_rate: f64,
) f64 {
    const candidate = parameter - learning_rate * (gradient + l2_rate * parameter);
    return softThreshold(candidate, learning_rate * l1_rate);
}

/// Produce a padded, reduced Householder QR factor and projected target for one row shard.
pub fn qrPartial(
    features: []const f64,
    targets: []const f64,
    rows: usize,
    columns: usize,
    fit_intercept: bool,
    matrix: []f64,
    target: []f64,
    reflector: []f64,
    output: []f64,
) void {
    const design_columns = columns + @as(usize, if (fit_intercept) 1 else 0);
    const output_stride = design_columns * design_columns + design_columns + 1;
    @memset(matrix, 0);
    @memset(target, 0);
    @memset(reflector, 0);
    @memset(output[0..output_stride], 0);

    var target_squared_norm: f64 = 0;
    var row: usize = 0;
    while (row < rows) : (row += 1) {
        var column: usize = 0;
        while (column < columns) : (column += 1) {
            matrix[row * design_columns + column] = features[row * columns + column];
        }
        if (fit_intercept) matrix[row * design_columns + columns] = 1;
        target[row] = targets[row];
        target_squared_norm += targets[row] * targets[row];
    }

    const factor_rows = @min(rows, design_columns);
    var pivot: usize = 0;
    while (pivot < factor_rows) : (pivot += 1) {
        var norm_squared: f64 = 0;
        row = pivot;
        while (row < rows) : (row += 1) {
            const value = matrix[row * design_columns + pivot];
            norm_squared += value * value;
        }
        if (!(norm_squared > 0)) continue;

        const norm = @sqrt(norm_squared);
        const first = matrix[pivot * design_columns + pivot];
        const alpha = if (first >= 0) -norm else norm;
        row = pivot;
        while (row < rows) : (row += 1) {
            reflector[row] = matrix[row * design_columns + pivot];
        }
        reflector[pivot] -= alpha;
        var reflector_norm_squared: f64 = 0;
        row = pivot;
        while (row < rows) : (row += 1) {
            reflector_norm_squared += reflector[row] * reflector[row];
        }
        if (!(reflector_norm_squared > 0)) continue;
        const scale = 2 / reflector_norm_squared;

        var column = pivot;
        while (column < design_columns) : (column += 1) {
            var projection: f64 = 0;
            row = pivot;
            while (row < rows) : (row += 1) {
                projection += reflector[row] * matrix[row * design_columns + column];
            }
            projection *= scale;
            row = pivot;
            while (row < rows) : (row += 1) {
                matrix[row * design_columns + column] -= projection * reflector[row];
            }
        }
        var target_projection: f64 = 0;
        row = pivot;
        while (row < rows) : (row += 1) {
            target_projection += reflector[row] * target[row];
        }
        target_projection *= scale;
        row = pivot;
        while (row < rows) : (row += 1) {
            target[row] -= target_projection * reflector[row];
        }
        matrix[pivot * design_columns + pivot] = alpha;
        row = pivot + 1;
        while (row < rows) : (row += 1) {
            matrix[row * design_columns + pivot] = 0;
        }
    }

    var output_row: usize = 0;
    while (output_row < factor_rows) : (output_row += 1) {
        var column: usize = output_row;
        while (column < design_columns) : (column += 1) {
            output[output_row * design_columns + column] =
                matrix[output_row * design_columns + column];
        }
        output[design_columns * design_columns + output_row] = target[output_row];
    }
    output[output_stride - 1] = target_squared_norm;
}

/// Solve a possibly rank-deficient least-squares system using column-pivoted Householder QR.
pub fn leastSquaresPivotedQr(
    matrix: []f64,
    target: []f64,
    reflector: []f64,
    pivoted_solution: []f64,
    rows: usize,
    columns: usize,
    rank_tolerance: f64,
    permutation: []u32,
    output: []f64,
) usize {
    @memset(output[0..columns], 0);
    var column: usize = 0;
    while (column < columns) : (column += 1) permutation[column] = @intCast(column);

    const factor_steps = @min(rows, columns);
    var leading_norm: f64 = 0;
    var rank: usize = 0;
    var pivot: usize = 0;
    while (pivot < factor_steps) : (pivot += 1) {
        var best_column = pivot;
        var best_norm_squared: f64 = 0;
        column = pivot;
        while (column < columns) : (column += 1) {
            var norm_squared: f64 = 0;
            var row = pivot;
            while (row < rows) : (row += 1) {
                const value = matrix[row * columns + column];
                norm_squared += value * value;
            }
            if (norm_squared > best_norm_squared) {
                best_norm_squared = norm_squared;
                best_column = column;
            }
        }
        if (!(best_norm_squared > 0)) break;
        const norm = @sqrt(best_norm_squared);
        if (pivot == 0) leading_norm = norm;
        if (!(norm > rank_tolerance * leading_norm)) break;

        if (best_column != pivot) {
            var row: usize = 0;
            while (row < rows) : (row += 1) {
                std.mem.swap(
                    f64,
                    &matrix[row * columns + pivot],
                    &matrix[row * columns + best_column],
                );
            }
            std.mem.swap(u32, &permutation[pivot], &permutation[best_column]);
        }

        const first = matrix[pivot * columns + pivot];
        const alpha = if (first >= 0) -norm else norm;
        var row = pivot;
        while (row < rows) : (row += 1) reflector[row] = matrix[row * columns + pivot];
        reflector[pivot] -= alpha;
        var reflector_norm_squared: f64 = 0;
        row = pivot;
        while (row < rows) : (row += 1) reflector_norm_squared += reflector[row] * reflector[row];
        if (!(reflector_norm_squared > 0)) break;
        const scale = 2 / reflector_norm_squared;

        column = pivot;
        while (column < columns) : (column += 1) {
            var projection: f64 = 0;
            row = pivot;
            while (row < rows) : (row += 1) projection += reflector[row] * matrix[row * columns + column];
            projection *= scale;
            row = pivot;
            while (row < rows) : (row += 1) matrix[row * columns + column] -= projection * reflector[row];
        }
        var target_projection: f64 = 0;
        row = pivot;
        while (row < rows) : (row += 1) target_projection += reflector[row] * target[row];
        target_projection *= scale;
        row = pivot;
        while (row < rows) : (row += 1) target[row] -= target_projection * reflector[row];
        matrix[pivot * columns + pivot] = alpha;
        row = pivot + 1;
        while (row < rows) : (row += 1) matrix[row * columns + pivot] = 0;
        rank += 1;
    }

    @memset(pivoted_solution[0..columns], 0);
    var reverse = rank;
    while (reverse > 0) {
        reverse -= 1;
        var value = target[reverse];
        column = reverse + 1;
        while (column < rank) : (column += 1) {
            value -= matrix[reverse * columns + column] * pivoted_solution[column];
        }
        const diagonal = matrix[reverse * columns + reverse];
        pivoted_solution[reverse] = value / diagonal;
    }
    column = 0;
    while (column < columns) : (column += 1) {
        output[@as(usize, permutation[column])] = pivoted_solution[column];
    }
    return rank;
}
