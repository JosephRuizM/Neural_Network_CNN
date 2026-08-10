#pragma once
#include "Layer.h"
#include "Matrix.h"
#include <vector>

class PoolingLayer : public Layer {
private:
    size_t pool_size; // Tamaño del bloque de reducción (normalmente 2)
    size_t stride;    // Cuántos píxeles se desplaza el bloque (normalmente 2)

    Matrix last_input; // Guardamos las dimensiones de entrada para el backward

    // Matriz para recordar las posiciones del valor máximo (esencial para el backward)
    // Guardará un '1.0' en la posición del máximo y '0.0' en las demás
    Matrix max_indices_mask;

public:
    // Constructor con valores por defecto estándar
    PoolingLayer(size_t size = 2, size_t pool_stride = 2);

    // Métodos de la interfaz Layer
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& output_gradient) override;
};
