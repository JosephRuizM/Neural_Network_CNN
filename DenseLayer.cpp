#include "DenseLayer.h"
#include <random>
#include <stdexcept>
#include <cmath>

DenseLayer::DenseLayer(size_t num_inputs, size_t num_outputs, double lr)
    : input_size(num_inputs), output_size(num_outputs), learning_rate(lr),
    weights(num_outputs, num_inputs, 1), last_flattened_input(1, 1, 1) {

    std::default_random_engine generator(54321);
    std::normal_distribution<double> distribution(0.0, std::sqrt(2.0 / num_inputs));

    for (size_t r = 0; r < output_size; ++r) {
        for (size_t c = 0; c < input_size; ++c) {
            weights.at(r, c, 0) = distribution(generator);
        }
        biases.push_back(0.0);
    }
}



Matrix DenseLayer::forward(const Matrix& input) {
    size_t in_rows = input.get_row_count();
    size_t in_cols = input.get_column_count();
    size_t in_channels = input.get_channel_count();
    size_t total_elements = in_rows * in_cols * in_channels;

    if (total_elements != input_size) {
        throw std::invalid_argument("DenseLayer input size mismatch.");
    }

    last_flattened_input = Matrix(input_size, 1, 1);
    size_t index = 0;
    for (size_t ch = 0; ch < in_channels; ++ch) {
        for (size_t r = 0; r < in_rows; ++r) {
            for (size_t c = 0; c < in_cols; ++c) {
                last_flattened_input.at(index++, 0, 0) = input.at(r, c, ch);
            }
        }
    }

    Matrix output(output_size, 1, 1);
    for (size_t i = 0; i < output_size; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < input_size; ++j) {
            sum += weights.at(i, j, 0) * last_flattened_input.at(j, 0, 0);
        }
        output.at(i, 0, 0) = sum + biases[i];
    }
    return output;
}

Matrix DenseLayer::backward(const Matrix& output_gradient) {
    Matrix input_gradient(input_size, 1, 1);

    for (size_t i = 0; i < output_size; ++i) {
        double grad_val = output_gradient.at(i, 0, 0);
        biases[i] -= learning_rate * grad_val;

        for (size_t j = 0; j < input_size; ++j) {
            input_gradient.at(j, 0, 0) += weights.at(i, j, 0) * grad_val;
            weights.at(i, j, 0) -= learning_rate * last_flattened_input.at(j, 0, 0) * grad_val;
        }
    }
    return input_gradient;
}
