#pragma once
#include "Layer.h"
#include "Matrix.h"
#include <vector>

class DenseLayer : public Layer {
private:
    size_t input_size;
    size_t output_size;
    double learning_rate;

    Matrix weights;              // Matriz de pesos: dimensiones (output_size x input_size x 1)
    std::vector<double> biases;  // Sesgos para cada neurona de salida
    Matrix last_flattened_input; // Guardamos la entrada "aplastada" para el backward

public:
    // Constructor: Define cuántas neuronas entran y cuántas salen
    DenseLayer(size_t num_inputs, size_t num_outputs, double lr);

    // Métodos heredados obligatorios de la interfaz Layer
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& output_gradient) override;
};

