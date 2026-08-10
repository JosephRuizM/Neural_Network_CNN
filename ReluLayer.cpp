#include "ReluLayer.h"
#include <algorithm>

ReluLayer::ReluLayer() : last_input(1, 1, 1) {}

Matrix ReluLayer::forward(const Matrix& input) {
    last_input = input; // Guardamos el estado para el backward

    size_t rows = input.get_row_count();
    size_t cols = input.get_column_count();
    size_t channels = input.get_channel_count();

    Matrix output(rows, cols, channels);

    for (size_t ch = 0; ch < channels; ++ch) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                double val = input.at(r, c, ch);
                // Si el valor es menor a 0, se convierte en 0.0 (f(x) = max(0, x))
                output.at(r, c, ch) = (val > 0.0) ? val : 0.0;
            }
        }
    }

    return output;
}

Matrix ReluLayer::backward(const Matrix& output_gradient) {
    size_t rows = last_input.get_row_count();
    size_t cols = last_input.get_column_count();
    size_t channels = last_input.get_channel_count();

    Matrix input_gradient(rows, cols, channels);

    for (size_t ch = 0; ch < channels; ++ch) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                // Si la entrada original era positiva, el error pasa idéntico (derivada = 1)
                // Si era negativa o cero, el error se bloquea por completo (derivada = 0)
                if (last_input.at(r, c, ch) > 0.0) {
                    input_gradient.at(r, c, ch) = output_gradient.at(r, c, ch);
                }
                else {
                    input_gradient.at(r, c, ch) = 0.0;
                }
            }
        }
    }

    return input_gradient;
}
