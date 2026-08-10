#pragma once
#include "Layer.h"
#include "Matrix.h"

class SoftmaxLayer : public Layer {
private:
    Matrix last_output; // Guardamos las probabilidades obtenidas para usarlas en el backward

public:
    SoftmaxLayer();

    Matrix forward(const Matrix& input) override;
    Matrix backward(const Matrix& target_probabilities) override;
};
