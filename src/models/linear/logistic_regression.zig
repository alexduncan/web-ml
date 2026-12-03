//! Row-major logistic regression SGD kernels compiled to WebAssembly.

const math = @import("linear_math.zig");

export fn abi_version() u32 {
    return 1;
}

/// Compute independent weighted sigmoid gradients for one feature shard.
/// Output layout per class is `[dW..., db, weightedLoss]`.
export fn logistic_gradient(
    features_ptr: [*]const f64,
    targets_ptr: [*]const f64,
    sample_weights_ptr: [*]const f64,
    normalizers_ptr: [*]const f64,
    weights_ptr: [*]const f64,
    biases_ptr: [*]const f64,
    rows: u32,
    columns: u32,
    outputs: u32,
    output_ptr: [*]f64,
) void {
    const row_count: usize = @as(usize, rows);
    const column_count: usize = @as(usize, columns);
    const output_count: usize = @as(usize, outputs);
    const stride = column_count + 2;
    @memset(output_ptr[0 .. output_count * stride], 0);

    var row: usize = 0;
    while (row < row_count) : (row += 1) {
        const feature_row = features_ptr[row * column_count .. (row + 1) * column_count];
        var output: usize = 0;
        while (output < output_count) : (output += 1) {
            const weight = sample_weights_ptr[row * output_count + output];
            const target = targets_ptr[row * output_count + output];
            const normalizer = normalizers_ptr[output];
            const offset = output * stride;
            const score = biases_ptr[output] + math.dot(
                feature_row,
                weights_ptr[output * column_count .. (output + 1) * column_count],
            );
            const probability = math.stableSigmoid(score);
            const residual = (probability - target) * weight / normalizer;
            var column: usize = 0;
            while (column < column_count) : (column += 1)
                output_ptr[offset + column] += feature_row[column] * residual;
            output_ptr[offset + column_count] += residual;
            const stable_loss = @max(score, 0) - score * target + @log(1 + @exp(-@abs(score)));
            output_ptr[offset + column_count + 1] += stable_loss * weight / normalizer;
        }
    }
}

/// Deterministically reduce shard gradients, apply L2 gradient and L1 proximal penalties,
/// then perform one SGD update. Output contains updated parameters followed by mean loss.
export fn logistic_update(
    state_ptr: [*]const f64,
    partials_ptr: [*]const f64,
    partial_count: u32,
    columns: u32,
    outputs: u32,
    learning_rate: f64,
    l1_rate: f64,
    l2_rate: f64,
    fit_intercept: u32,
    output_ptr: [*]f64,
) void {
    const column_count: usize = @as(usize, columns);
    const output_count: usize = @as(usize, outputs);
    const state_stride = column_count + 1;
    const partial_stride = column_count + 2;
    const parameter_count = output_count * state_stride;
    @memcpy(output_ptr[0..parameter_count], state_ptr[0..parameter_count]);

    var mean_loss: f64 = 0;
    var head: usize = 0;
    while (head < output_count) : (head += 1) {
        const state_offset = head * state_stride;
        const partial_offset = head * partial_stride;
        var column: usize = 0;
        while (column < column_count) : (column += 1) {
            var gradient: f64 = 0;
            var shard: usize = 0;
            while (shard < partial_count) : (shard += 1)
                gradient += partials_ptr[shard * output_count * partial_stride + partial_offset + column];
            output_ptr[state_offset + column] = math.proximalSgdUpdate(
                output_ptr[state_offset + column],
                gradient,
                learning_rate,
                l1_rate,
                l2_rate,
            );
            mean_loss += l1_rate * @abs(state_ptr[state_offset + column]) +
                0.5 * l2_rate * state_ptr[state_offset + column] * state_ptr[state_offset + column];
        }
        if (fit_intercept != 0) {
            var bias_gradient: f64 = 0;
            var shard: usize = 0;
            while (shard < partial_count) : (shard += 1)
                bias_gradient += partials_ptr[shard * output_count * partial_stride + partial_offset + column_count];
            output_ptr[state_offset + column_count] -= learning_rate * bias_gradient;
        }
        var shard: usize = 0;
        while (shard < partial_count) : (shard += 1)
            mean_loss += partials_ptr[shard * output_count * partial_stride + partial_offset + column_count + 1];
    }
    output_ptr[parameter_count] = mean_loss / @as(f64, @floatFromInt(output_count));
}

/// Predict independent sigmoid probabilities for row-major feature rows.
export fn logistic_predict(
    features_ptr: [*]const f64,
    weights_ptr: [*]const f64,
    biases_ptr: [*]const f64,
    rows: u32,
    columns: u32,
    outputs: u32,
    output_ptr: [*]f64,
) void {
    const row_count: usize = @as(usize, rows);
    const column_count: usize = @as(usize, columns);
    const output_count: usize = @as(usize, outputs);
    var row: usize = 0;
    while (row < row_count) : (row += 1) {
        const feature_row = features_ptr[row * column_count .. (row + 1) * column_count];
        var output: usize = 0;
        while (output < output_count) : (output += 1) {
            const score = biases_ptr[output] + math.dot(
                feature_row,
                weights_ptr[output * column_count .. (output + 1) * column_count],
            );
            output_ptr[row * output_count + output] = math.stableSigmoid(score);
        }
    }
}
