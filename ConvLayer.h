#pragma once
#include "Layer.h"
#include "Matrix.h"
#include <vector>

class ConvLayer : public Layer {
private:
    size_t filter_count;
    size_t filter_rows;
    size_t filter_cols;
    double learning_rate;

    std::vector<Matrix> filters; // Los pesos (weights) de la capa
    std::vector<double> biases;  // Los sesgos (biases) de cada filtro

    Matrix last_input;           // Guardamos la entrada para usarla en el backward

public:
    // Constructor: Inicializa las dimensiones y los filtros aleatoriamente
    ConvLayer(size_t num_filters, size_t f_rows, size_t f_cols, double lr);

    // Métodos heredados obligatorios de la interfaz Layer
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& output_gradient) override;
};
