#pragma once
#include "Layer.h"
#include "Matrix.h"

class ReluLayer : public Layer {
private:
    Matrix last_input; // Necesitamos guardar la entrada para saber cuáles eran negativos en el backward

public:
    ReluLayer();

    // Métodos heredados de la interfaz Layer
    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& output_gradient) override;
};
