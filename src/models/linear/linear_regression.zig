//! High-performance implementation of Linear Regression for compilation to WebAssembly.
//! It supports rank-aware QR least squares, Ridge regularization (L2), full-batch SGD gradients,
//! and shared proximal updates. Legacy normal-equation kernels remain available internally for
//! comparison. Memory is managed externally and passed via pointers.

const std = @import("std");
const math = @import("linear_math.zig");

/// Returns the version of this module so the host environment can ensure compatibility.
export fn abi_version() u32 {
    return 2;
}

/// Compute a padded row-shard QR factor and the projected target.
export fn linear_qr_partial(
    features_ptr: [*]const f64,
    targets_ptr: [*]const f64,
    rows: u32,
    columns: u32,
    fit_intercept: u32,
    scratch_ptr: [*]f64,
    output_ptr: [*]f64,
) void {
    const row_count: usize = @as(usize, rows);
    const column_count: usize = @as(usize, columns);
    const design_columns = column_count + @as(usize, if (fit_intercept != 0) 1 else 0);
    const matrix_count = row_count * design_columns;
    math.qrPartial(
        features_ptr[0 .. row_count * column_count],
        targets_ptr[0..row_count],
        row_count,
        column_count,
        fit_intercept != 0,
        scratch_ptr[0..matrix_count],
        scratch_ptr[matrix_count .. matrix_count + row_count],
        scratch_ptr[matrix_count + row_count .. matrix_count + 2 * row_count],
        output_ptr[0 .. design_columns * design_columns + design_columns + 1],
    );
}

/// Reduce row-shard QR factors and solve the regularized least-squares problem.
export fn linear_qr_solve(
    partials_ptr: [*]const f64,
    partial_count: u32,
    rows: u32,
    columns: u32,
    fit_intercept: u32,
    regularization: f64,
    unregularized_ptr: [*]const u32,
    unregularized_count: u32,
    rank_tolerance: f64,
    scratch_ptr: [*]f64,
    permutation_ptr: [*]u32,
    output_ptr: [*]f64,
) u32 {
    const column_count: usize = @as(usize, columns);
    const design_columns = column_count + @as(usize, if (fit_intercept != 0) 1 else 0);
    const partial_stride = design_columns * design_columns + design_columns + 1;
    const data_rows = @as(usize, partial_count) * design_columns;
    const has_penalty_rows = regularization > 0;
    const solve_rows = data_rows + (if (has_penalty_rows) design_columns else 0);
    const matrix_count = solve_rows * design_columns;
    const matrix = scratch_ptr[0..matrix_count];
    const target = scratch_ptr[matrix_count .. matrix_count + solve_rows];
    const reflector = scratch_ptr[matrix_count + solve_rows .. matrix_count + 2 * solve_rows];
    const pivoted_solution = scratch_ptr[matrix_count + 2 * solve_rows .. matrix_count + 2 * solve_rows + design_columns];
    @memset(matrix, 0);
    @memset(target, 0);

    var target_squared_norm: f64 = 0;
    var projected_squared_norm: f64 = 0;
    var shard: usize = 0;
    while (shard < partial_count) : (shard += 1) {
        const partial_offset = shard * partial_stride;
        target_squared_norm += partials_ptr[partial_offset + design_columns * design_columns + design_columns];
        var factor_row: usize = 0;
        while (factor_row < design_columns) : (factor_row += 1) {
            const destination_row = shard * design_columns + factor_row;
            var factor_column: usize = 0;
            while (factor_column < design_columns) : (factor_column += 1) {
                matrix[destination_row * design_columns + factor_column] =
                    partials_ptr[partial_offset + factor_row * design_columns + factor_column];
            }
            const projected = partials_ptr[partial_offset + design_columns * design_columns + factor_row];
            target[destination_row] = projected;
            projected_squared_norm += projected * projected;
        }
    }

    if (has_penalty_rows) {
        const penalty_scale = @sqrt((@as(f64, @floatFromInt(rows)) * regularization) / 2);
        var column: usize = 0;
        while (column < column_count) : (column += 1) {
            if (!isUnregularized(@intCast(column), unregularized_ptr, unregularized_count))
                matrix[(data_rows + column) * design_columns + column] = penalty_scale;
        }
    }

    const rank = math.leastSquaresPivotedQr(
        matrix,
        target,
        reflector,
        pivoted_solution,
        solve_rows,
        design_columns,
        rank_tolerance,
        permutation_ptr[0..design_columns],
        output_ptr[0..design_columns],
    );

    var residual_squared_norm = target_squared_norm - projected_squared_norm;
    shard = 0;
    while (shard < partial_count) : (shard += 1) {
        const partial_offset = shard * partial_stride;
        var factor_row: usize = 0;
        while (factor_row < design_columns) : (factor_row += 1) {
            var fitted_projection: f64 = 0;
            var factor_column: usize = 0;
            while (factor_column < design_columns) : (factor_column += 1) {
                fitted_projection += partials_ptr[partial_offset + factor_row * design_columns + factor_column] *
                    output_ptr[factor_column];
            }
            const projected = partials_ptr[partial_offset + design_columns * design_columns + factor_row];
            const residual = projected - fitted_projection;
            residual_squared_norm += residual * residual;
        }
    }

    output_ptr[column_count] = if (fit_intercept != 0) output_ptr[column_count] else 0;
    output_ptr[column_count + 1] = @max(0, residual_squared_norm) / @as(f64, @floatFromInt(rows));
    output_ptr[column_count + 2] = @floatFromInt(rank);
    return 1;
}

/// Reduce ordered gradient partials and apply the shared proximal SGD contract.
export fn linear_optimizer_update(
    state_ptr: [*]const f64,
    partials_ptr: [*]const f64,
    partial_count: u32,
    parameter_count: u32,
    loss_divisor: f64,
    learning_rate: f64,
    l1_rate: f64,
    l2_rate: f64,
    unregularized_ptr: [*]const u32,
    unregularized_count: u32,
    output_ptr: [*]f64,
) u32 {
    const count: usize = @as(usize, parameter_count);
    const partial_stride = count + 1;
    @memcpy(output_ptr[0..count], state_ptr[0..count]);

    var loss: f64 = 0;
    var parameter: usize = 0;
    while (parameter < count) : (parameter += 1) {
        var gradient: f64 = 0;
        var shard: usize = 0;
        while (shard < partial_count) : (shard += 1)
            gradient += partials_ptr[shard * partial_stride + parameter];
        const penalty_l1 = if (isUnregularized(@intCast(parameter), unregularized_ptr, unregularized_count)) 0 else l1_rate;
        const penalty_l2 = if (isUnregularized(@intCast(parameter), unregularized_ptr, unregularized_count)) 0 else l2_rate;
        output_ptr[parameter] = math.proximalSgdUpdate(
            state_ptr[parameter],
            gradient,
            learning_rate,
            penalty_l1,
            penalty_l2,
        );
    }
    var shard: usize = 0;
    while (shard < partial_count) : (shard += 1)
        loss += partials_ptr[shard * partial_stride + count];
    output_ptr[count] = loss / loss_divisor;
    return 1;
}

/// Computes the sufficient statistics required to solve the normal equations in a single pass.
/// It calculates the Gram matrix (X^T X), the feature-target product (X^T Y), and the
/// column sums needed for mean-centering (if an intercept is fit later).
///
/// The `output_ptr` buffer must be large enough to hold:
/// columns*columns (Gram) + columns (X^T Y) + columns (Sum X) + 2 (Sum Y, Sum Y^2).
export fn linear_ols_statistics(
    features_ptr: [*]const f64,
    targets_ptr: [*]const f64,
    rows: u32,
    columns: u32,
    output_ptr: [*]f64,
) void {
    // Map raw pointers to slices for safer and more readable indexed access.
    const features = features_ptr[0 .. @as(usize, rows) * columns];
    const targets = targets_ptr[0..rows];

    // Partition the output buffer into slices for each statistic.
    const gram_count = @as(usize, columns) * columns;
    const gram = output_ptr[0..gram_count];
    const xty = output_ptr[gram_count .. gram_count + columns];
    const sum_x = output_ptr[gram_count + columns .. gram_count + 2 * columns];

    // Tail indices for scalar sums: sum(Y) and sum(Y^2).
    const tail = gram_count + 2 * columns;

    @memset(gram, 0);
    @memset(xty, 0);
    @memset(sum_x, 0);
    output_ptr[tail] = 0;
    output_ptr[tail + 1] = 0;

    // Single pass over the dataset to accumulate sums and cross-products.
    var row: usize = 0;
    while (row < rows) : (row += 1) {
        const target = targets[row];
        output_ptr[tail] += target;
        output_ptr[tail + 1] += target * target;

        var column: usize = 0;
        while (column < columns) : (column += 1) {
            const value = features[row * columns + column];
            sum_x[column] += value;
            xty[column] += value * target;

            var other: usize = column;
            // Compute only the upper triangle of the Gram matrix (X^T X)
            // to save redundant multiplication cycles.
            while (other < columns) : (other += 1) {
                gram[column * columns + other] += value * features[row * columns + other];
            }
        }
    }

    // Mirror the calculated upper triangle to the lower triangle
    // to complete the symmetric Gram matrix.
    var r: usize = 0;
    while (r < columns) : (r += 1) {
        var c: usize = r + 1;
        while (c < columns) : (c += 1) {
            gram[c * columns + r] = gram[r * columns + c];
        }
    }
}

/// Solves the normal equations: (X^T X + \lambda I) w = X^T Y
/// Uses Gaussian elimination with partial pivoting to find the optimal weights.
/// Returns 1 on success, or 0 if the matrix is singular (unsolvable).
export fn linear_ols_solve(
    statistics_ptr: [*]const f64,
    rows: u32,
    columns: u32,
    fit_intercept: u32,
    regularization: f64,
    unregularized_ptr: [*]const u32,
    unregularized_count: u32,
    scratch_ptr: [*]f64,
    output_ptr: [*]f64,
) u32 {
    const n = @as(usize, columns);
    const sample_count = @as(f64, @floatFromInt(rows));

    // Reconstruct the statistics slices from the input pointer.
    const gram_count = n * n;
    const gram = statistics_ptr[0..gram_count];
    const xty = statistics_ptr[gram_count .. gram_count + n];
    const sum_x = statistics_ptr[gram_count + n .. gram_count + 2 * n];
    const sum_y = statistics_ptr[gram_count + 2 * n];
    const y_squared = statistics_ptr[gram_count + 2 * n + 1];

    // Set up scratch buffers for matrix manipulation (so we don't mutate the raw statistics).
    const matrix = scratch_ptr[0..gram_count];
    const rhs = scratch_ptr[gram_count .. gram_count + n];
    @memcpy(matrix, gram);
    @memcpy(rhs, xty);

    var centered_y_squared = y_squared;

    // Apply mean centering to the covariance matrix if we need to fit an intercept.
    // This mathematically removes the need to calculate the intercept during the matrix solve.
    if (fit_intercept != 0) {
        centered_y_squared -= (sum_y * sum_y) / sample_count;
        var row: usize = 0;
        while (row < n) : (row += 1) {
            rhs[row] -= sum_x[row] * sum_y / sample_count;
            var column: usize = 0;
            while (column < n) : (column += 1) {
                matrix[row * n + column] -= sum_x[row] * sum_x[column] / sample_count;
            }
        }
    }

    // Apply Ridge (L2) Regularization to the diagonal of the matrix.
    // A small epsilon (1e-12) is added for numerical stability even when regularization is 0.
    const penalty_scale = (sample_count * regularization) / 2.0 + 1e-12;
    var diagonal: usize = 0;
    while (diagonal < n) : (diagonal += 1) {
        if (!isUnregularized(@intCast(diagonal), unregularized_ptr, unregularized_count))
            matrix[diagonal * n + diagonal] += penalty_scale;
    }

    // Gaussian Elimination with Partial Pivoting.
    var pivot_column: usize = 0;
    while (pivot_column < n) : (pivot_column += 1) {
        var pivot_row = pivot_column;
        var pivot_magnitude = @abs(matrix[pivot_row * n + pivot_column]);

        // Find the largest absolute value in the current column to use as the pivot.
        // This prevents division by zero and reduces floating-point round-off errors.
        var candidate = pivot_column + 1;
        while (candidate < n) : (candidate += 1) {
            const magnitude = @abs(matrix[candidate * n + pivot_column]);
            if (magnitude > pivot_magnitude) {
                pivot_row = candidate;
                pivot_magnitude = magnitude;
            }
        }

        // If the max pivot is 0 or NaN, the matrix is singular and cannot be inverted.
        if (!(pivot_magnitude > 0) or pivot_magnitude != pivot_magnitude) return 0;

        // Swap rows to put the pivot on the diagonal.
        if (pivot_row != pivot_column) {
            var column: usize = 0;
            while (column < n) : (column += 1) {
                std.mem.swap(f64, &matrix[pivot_column * n + column], &matrix[pivot_row * n + column]);
            }
            std.mem.swap(f64, &rhs[pivot_column], &rhs[pivot_row]);
        }

        // Eliminate the entries below the pivot.
        const pivot = matrix[pivot_column * n + pivot_column];
        candidate = pivot_column + 1;
        while (candidate < n) : (candidate += 1) {
            const factor = matrix[candidate * n + pivot_column] / pivot;
            matrix[candidate * n + pivot_column] = 0;
            var column = pivot_column + 1;
            while (column < n) : (column += 1) {
                matrix[candidate * n + column] -= factor * matrix[pivot_column * n + column];
            }
            rhs[candidate] -= factor * rhs[pivot_column];
        }
    }

    // Back-substitution to solve for the weights (stored into output_ptr).
    var reverse = n;
    while (reverse > 0) {
        reverse -= 1;
        var value = rhs[reverse];
        var column = reverse + 1;
        while (column < n) : (column += 1) {
            value -= matrix[reverse * n + column] * output_ptr[column];
        }
        const pivot = matrix[reverse * n + reverse];
        if (!(@abs(pivot) > 0) or pivot != pivot) return 0;
        output_ptr[reverse] = value / pivot;
    }

    // Calculate the training loss (Mean Squared Error).
    var weighted_xty: f64 = 0;
    var quadratic: f64 = 0;
    var row: usize = 0;
    while (row < n) : (row += 1) {
        var rhs_value = xty[row];
        if (fit_intercept != 0) rhs_value -= sum_x[row] * sum_y / sample_count;
        weighted_xty += output_ptr[row] * rhs_value;

        var row_product: f64 = 0;
        var column: usize = 0;
        while (column < n) : (column += 1) {
            var gram_value = gram[row * n + column];
            if (fit_intercept != 0) gram_value -= sum_x[row] * sum_x[column] / sample_count;
            row_product += gram_value * output_ptr[column];
        }
        quadratic += output_ptr[row] * row_product;
    }

    // Recover the intercept (bias) from the centered data.
    var bias: f64 = 0;
    if (fit_intercept != 0) {
        bias = sum_y / sample_count;
        var column: usize = 0;
        while (column < n) : (column += 1) {
            bias -= sum_x[column] * output_ptr[column] / sample_count;
        }
    }

    const loss = @max(0, (centered_y_squared - 2 * weighted_xty + quadratic) / sample_count);

    // Store final bias and loss at the end of the weights array.
    output_ptr[n] = bias;
    output_ptr[n + 1] = loss;
    return 1;
}

/// Calculates the gradient of the Mean Squared Error (MSE) with respect to the weights.
/// This is used for iterative optimization (like Gradient Descent) rather than a direct solve.
export fn linear_gradient(
    features_ptr: [*]const f64,
    targets_ptr: [*]const f64,
    weights_ptr: [*]const f64,
    rows: u32,
    columns: u32,
    total_rows: u32, // Allows proper scaling when evaluating mini-batches
    bias: f64,
    output_ptr: [*]f64,
) void {
    const rows_count = @as(usize, rows);
    const n = @as(usize, columns);
    const total = @as(f64, @floatFromInt(total_rows));

    const gradient = output_ptr[0..n];
    @memset(gradient, 0);

    var bias_gradient: f64 = 0;
    var squared_error: f64 = 0;

    var row: usize = 0;
    while (row < rows_count) : (row += 1) {
        // Calculate the predicted target value (y = Xw + b)
        const prediction = bias + math.dot(
            features_ptr[row * n .. (row + 1) * n],
            weights_ptr[0..n],
        );

        // Calculate the residual (error)
        const residual = prediction - targets_ptr[row];
        bias_gradient += residual;
        squared_error += residual * residual;

        // Accumulate gradients based on the chain rule
        var column: usize = 0;
        while (column < n) : (column += 1) {
            gradient[column] += 2 * features_ptr[row * n + column] * residual / total;
        }
    }

    // Output the bias gradient and the total squared error for this batch
    output_ptr[n] = 2 * bias_gradient / total;
    output_ptr[n + 1] = squared_error;
}

/// Computes predictions for a dataset given a set of learned weights and a bias term.
/// The `output_ptr` array will be populated with the resulting y-hat values.
export fn linear_predict(
    features_ptr: [*]const f64,
    weights_ptr: [*]const f64,
    rows: u32,
    columns: u32,
    bias: f64,
    output_ptr: [*]f64,
) void {
    const n = @as(usize, columns);
    var row: usize = 0;
    while (row < rows) : (row += 1) {
        const prediction = bias + math.dot(
            features_ptr[row * n .. (row + 1) * n],
            weights_ptr[0..n],
        );
        output_ptr[row] = prediction;
    }
}

/// Internal helper function to check if a specific feature index should bypass regularization.
/// Useful for categorical features or specific variables where shrinkage isn't desired.
fn isUnregularized(index: u32, values: [*]const u32, count: u32) bool {
    var position: usize = 0;
    while (position < count) : (position += 1) {
        if (values[position] == index) return true;
    }
    return false;
}
