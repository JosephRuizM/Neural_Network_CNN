#include "SoftmaxLayer.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

SoftmaxLayer::SoftmaxLayer() : last_output(1, 1, 1) {}

Matrix SoftmaxLayer::forward(const Matrix& input) {
    size_t size = input.get_row_count();
    // Softmax espera recibir un vector plano (N x 1 x 1) proveniente de la capa densa
    if (input.get_column_count() != 1 || input.get_channel_count() != 1) {
        throw std::invalid_argument("SoftmaxLayer expects a flat vector input.");
    }

    Matrix output(size, 1, 1);

    // 1. Encontrar el valor máximo para estabilidad numérica (evita desbordamiento de bits)
    double max_val = input.at(0, 0, 0);
    for (size_t i = 1; i < size; ++i) {
        if (input.at(i, 0, 0) > max_val) {
            max_val = input.at(i, 0, 0);
        }
    }

    // 2. Calcular los exponenciales y su suma total
    double sum = 0.0;
    for (size_t i = 0; i < size; ++i) {
        double exp_val = std::exp(input.at(i, 0, 0) - max_val);
        output.at(i, 0, 0) = exp_val;
        sum += exp_val;
    }

    // 3. Dividir cada elemento entre la suma para obtener porcentajes reales (0.0 a 1.0)
    for (size_t i = 0; i < size; ++i) {
        output.at(i, 0, 0) /= sum;
    }

    last_output = output; // Guardamos las probabilidades calculadas para el backward
    return output;
}

Matrix SoftmaxLayer::backward(const Matrix& target_probabilities) {
    size_t size = last_output.get_row_count();
    Matrix input_gradient(size, 1, 1);

    // Combinado con la función de pérdida Cross-Entropy, la derivada matemática se simplifica de forma hermosa:
    // Gradiente = Probabilidad_Obtenida - Probabilidad_Real_Esperada
    for (size_t i = 0; i < size; ++i) {
        input_gradient.at(i, 0, 0) = last_output.at(i, 0, 0) - target_probabilities.at(i, 0, 0);
    }

    return input_gradient;
}
