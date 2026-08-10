#pragma once
#include <memory>

// Declaración adelantada: Le dice al compilador que la clase Matrix existe en otro lado
class Matrix;

class Layer {
public:
    // Destructor virtual obligatorio para evitar fugas de memoria al usar polimorfismo
    virtual ~Layer() = default;

    // Paso hacia adelante: Recibe la matriz de entrada y devuelve la matriz procesada
    virtual Matrix forward(const Matrix& input) = 0;

    // Paso hacia atrás: Recibe el gradiente del error y calcula cómo deben cambiar los pesos
    virtual Matrix backward(const Matrix& output_gradient) = 0;
};

