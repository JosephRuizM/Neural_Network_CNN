#include "ConvLayer.h"
#include <random>
#include <stdexcept>

ConvLayer::ConvLayer(size_t num_filters, size_t f_rows, size_t f_cols, double lr)
    : filter_count(num_filters), filter_rows(f_rows), filter_cols(f_cols),
    learning_rate(lr), last_input(1, 1, 1) { // Inicialización temporal de last_input

    // Inicializador aleatorio estándar (He/Xavier simplificado para el ejemplo)
    std::default_random_engine generator(12345); // Semilla fija para pruebas repetibles
    std::normal_distribution<double> distribution(0.0, 0.1);

    for (size_t i = 0; i < filter_count; ++i) {
        // Cada filtro procesa, por ejemplo, 1 canal de entrada (escala de grises)
        Matrix filter(filter_rows, filter_cols, 1);
        for (size_t r = 0; r < filter_rows; ++r) {
            for (size_t c = 0; c < filter_cols; ++c) {
                filter.at(r, c, 0) = distribution(generator);
            }
        }
        filters.push_back(filter);
        biases.push_back(0.0); // Los sesgos suelen iniciar en cero
    }
}

Matrix ConvLayer::forward(const Matrix& input) {
    // Guardamos una copia de la entrada actual porque la necesitaremos en el backward
    last_input = input;

    size_t input_rows = input.get_row_count();
    size_t input_cols = input.get_column_count();

    // El tamaño de salida de una convolución sin relleno (padding)
    size_t output_rows = input_rows - filter_rows + 1;
    size_t output_cols = input_cols - filter_cols + 1;

    // La matriz de salida tendrá tantos canales como filtros tenga esta capa
    Matrix output(output_rows, output_cols, filter_count);

    // Deslizar cada filtro sobre la imagen
    for (size_t f = 0; f < filter_count; ++f) {
        for (size_t r = 0; r < output_rows; ++r) {
            for (size_t c = 0; c < output_cols; ++c) {

                double sum = 0.0;
                // Multiplicación elemento a elemento del filtro sobre la región de la imagen
                for (size_t fr = 0; fr < filter_rows; ++fr) {
                    for (size_t fc = 0; fc < filter_cols; ++fc) {
                        sum += input.at(r + fr, c + fc, 0) * filters[f].at(fr, fc, 0);
                    }
                }
                // Añadir el sesgo correspondiente al filtro actual
                output.at(r, c, f) = sum + biases[f];
            }
        }
    }

    return output;
}

Matrix ConvLayer::backward(const Matrix& output_gradient) {
    // 1. Inicializar los gradientes que pasaremos a la capa anterior
    Matrix input_gradient(last_input.get_row_count(), last_input.get_column_count(), last_input.get_channel_count());

    // Crear matrices temporales para almacenar los cambios que necesitan los filtros (gradientes de pesos)
    std::vector<Matrix> filter_gradients;
    for (size_t f = 0; f < filter_count; ++f) {
        filter_gradients.emplace_back(filter_rows, filter_cols, 1);
    }

    size_t grad_rows = output_gradient.get_row_count();
    size_t grad_cols = output_gradient.get_column_count();

    // 2. Calcular los gradientes acumulando los errores mediante convoluciones
    for (size_t f = 0; f < filter_count; ++f) {
        double bias_gradient_sum = 0.0;

        for (size_t r = 0; r < grad_rows; ++r) {
            for (size_t c = 0; c < grad_cols; ++c) {
                // El gradiente del sesgo (bias) es simplemente la suma de los errores de su mapa de salida
                double grad_val = output_gradient.at(r, c, f);
                bias_gradient_sum += grad_val;

                // Calcular el gradiente para cada celda del filtro
                for (size_t fr = 0; fr < filter_rows; ++fr) {
                    for (size_t fc = 0; fc < filter_cols; ++fc) {
                        filter_gradients[f].at(fr, fc, 0) += last_input.at(r + fr, c + fc, 0) * grad_val;

                        // Calcular el gradiente que se propaga hacia la capa anterior
                        input_gradient.at(r + fr, c + fc, 0) += filters[f].at(fr, fc, 0) * grad_val;
                    }
                }
            }
        }
        // Actualizar el sesgo del filtro actual usando la tasa de aprendizaje
        biases[f] -= learning_rate * bias_gradient_sum;
    }

    // 3. ¡Actualizar los filtros de la red! (El aprendizaje real)
    for (size_t f = 0; f < filter_count; ++f) {
        for (size_t fr = 0; fr < filter_rows; ++fr) {
            for (size_t fc = 0; fc < filter_cols; ++fc) {
                filters[f].at(fr, fc, 0) -= learning_rate * filter_gradients[f].at(fr, fc, 0);
            }
        }
    }

    // Devolvemos el gradiente de entrada para que la capa previa continúe el entrenamiento
    return input_gradient;
}

