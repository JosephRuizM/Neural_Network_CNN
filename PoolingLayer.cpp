#include "PoolingLayer.h"
#include <algorithm>
#include <stdexcept>

PoolingLayer::PoolingLayer(size_t size, size_t pool_stride)
    : pool_size(size), stride(pool_stride), last_input(1, 1, 1), max_indices_mask(1, 1, 1) {
}

Matrix PoolingLayer::forward(const Matrix& input) {
    last_input = input;

    size_t in_rows = input.get_row_count();
    size_t in_cols = input.get_column_count();
    size_t channels = input.get_channel_count();

    // Calcular el nuevo tamaño de salida reducido
    size_t out_rows = (in_rows - pool_size) / stride + 1;
    size_t out_cols = (in_cols - pool_size) / stride + 1;

    Matrix output(out_rows, out_cols, channels);

    // Inicializar la máscara de índices con el mismo tamaño de la entrada original
    max_indices_mask = Matrix(in_rows, in_cols, channels);

    for (size_t ch = 0; ch < channels; ++ch) {
        for (size_t r = 0; r < out_rows; ++r) {
            for (size_t c = 0; c < out_cols; ++c) {

                size_t start_r = r * stride;
                size_t start_c = c * stride;

                double max_val = input.at(start_r, start_c, ch);
                size_t max_r = start_r;
                size_t max_c = start_c;

                // Buscar el valor máximo dentro del bloque de pool_size x pool_size
                for (size_t pr = 0; pr < pool_size; ++pr) {
                    for (size_t pc = 0; pc < pool_size; ++pc) {
                        double current_val = input.at(start_r + pr, start_c + pc, ch);
                        if (current_val > max_val) {
                            max_val = current_val;
                            max_r = start_r + pr;
                            max_c = start_c + pc;
                        }
                    }
                }

                // Guardar el valor máximo en la matriz de salida
                output.at(r, c, ch) = max_val;

                // Marcar en la máscara dónde se encontró el valor máximo
                max_indices_mask.at(max_r, max_c, ch) = 1.0;
            }
        }
    }

    return output;
}

Matrix PoolingLayer::backward(const Matrix& output_gradient) {
    size_t in_rows = last_input.get_row_count();
    size_t in_cols = last_input.get_column_count();
    size_t channels = last_input.get_channel_count();

    Matrix input_gradient(in_rows, in_cols, channels);

    // Re-calculamos el tamaño que tenía el mapa reducido antes de ser aplastado
    size_t out_rows = (in_rows - pool_size) / stride + 1;
    size_t out_cols = (in_cols - pool_size) / stride + 1;

    size_t flat_index = 0; // Índice continuo para recorrer el vector plano de la capa densa

    // El orden de los bucles debe ser idéntico al proceso de flattening
    for (size_t ch = 0; ch < channels; ++ch) {
        for (size_t r = 0; r < out_rows; ++r) {
            for (size_t c = 0; c < out_cols; ++c) {

                size_t start_r = r * stride;
                size_t start_c = c * stride;

                // Extraemos el valor del gradiente usando el mapeo plano (N x 1 x 1)
                double grad_val = output_gradient.at(flat_index++, 0, 0);

                // El error solo fluye hacia el píxel que fue el máximo original
                for (size_t pr = 0; pr < pool_size; ++pr) {
                    for (size_t pc = 0; pc < pool_size; ++pc) {
                        size_t curr_r = start_r + pr;
                        size_t curr_c = start_c + pc;

                        if (max_indices_mask.at(curr_r, curr_c, ch) == 1.0) {
                            input_gradient.at(curr_r, curr_c, ch) = grad_val;
                        }
                    }
                }
            }
        }
    }

    return input_gradient;
}
