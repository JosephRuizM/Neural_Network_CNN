// Neuron CNN.cpp : Este archivo contiene la función "main". La ejecución del programa comienza y termina ahí.
//
#include <iostream>
#include <vector>
#include <iomanip> // Necesario para darle formato bonito a los porcentajes
#include "Matrix.h"
#include "ConvLayer.h"
#include "PoolingLayer.h"
#include "DenseLayer.h"
#include "ReluLayer.h"
#include "SoftmaxLayer.h" // <- ¡Nuevo Include!

#include <fstream>
#include <stdexcept>

// Función auxiliar para invertir los bits (los archivos MNIST usan formato Big-Endian)
int reverse_int(int i) {
    unsigned char ch1, ch2, ch3, ch4;
    ch1 = i & 255;
    ch2 = (i >> 8) & 255;
    ch3 = (i >> 16) & 255;
    ch4 = (i >> 24) & 255;
    return ((int)ch1 << 24) + ((int)ch2 << 16) + ((int)ch3 << 8) + ch4;
}

// Lector oficial de imágenes MNIST
std::vector<Matrix> read_mnist_images(const std::string& path, int& number_of_images) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("No se pudo abrir el archivo de imagenes: " + path);
    }

    int magic_number = 0, n_rows = 0, n_cols = 0;
    file.read((char*)&magic_number, sizeof(magic_number));
    magic_number = reverse_int(magic_number);

    if (magic_number != 2051) {
        throw std::runtime_error("Archivo de imagenes MNIST invalido (Magic number incorrecto).");
    }

    file.read((char*)&number_of_images, sizeof(number_of_images));
    number_of_images = reverse_int(number_of_images);

    file.read((char*)&n_rows, sizeof(n_rows));
    n_rows = reverse_int(n_rows);

    file.read((char*)&n_cols, sizeof(n_cols));
    n_cols = reverse_int(n_cols);

    std::vector<Matrix> images;
    // Por seguridad e inicio rápido, limitaremos la carga a las primeras 1000 imágenes de prueba
    if (number_of_images > 1000) number_of_images = 1000;

    for (int i = 0; i < number_of_images; ++i) {
        Matrix img(n_rows, n_cols, 1);
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < n_cols; ++c) {
                unsigned char pixel = 0;
                file.read((char*)&pixel, sizeof(pixel));
                // Normalizamos el píxel de (0 a 255) a un rango decimal de (0.0 a 1.0) para la red
                img.at(r, c, 0) = (double)pixel / 255.0;
            }
        }
        images.push_back(img);
    }
    return images;
}

// Lector oficial de etiquetas MNIST
std::vector<int> read_mnist_labels(const std::string& path, int number_of_labels) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("No se pudo abrir el archivo de etiquetas: " + path);
    }

    int magic_number = 0, n_labels = 0;
    file.read((char*)&magic_number, sizeof(magic_number));
    magic_number = reverse_int(magic_number);

    if (magic_number != 2049) {
        throw std::runtime_error("Archivo de etiquetas MNIST invalido.");
    }

    file.read((char*)&n_labels, sizeof(n_labels));

    std::vector<int> labels;
    for (int i = 0; i < number_of_labels; ++i) {
        unsigned char label = 0;
        file.read((char*)&label, sizeof(label));
        labels.push_back((int)label);
    }
    return labels;
}


int main() {
    std::cout << "--- Iniciando Prueba de tu Framework CNN con Softmax ---\n";

    // 1. Crear una imagen simulada (28x28 pixeles, 1 canal de color)
    Matrix input_image(28, 28, 1);
    for (size_t r = 10; r < 18; ++r) {
        for (size_t c = 10; c < 18; ++c) {
            input_image.at(r, c, 0) = 1.0;
        }
    }

    // 2. Configurar la arquitectura de la red
    double lr = 0.01;
    ConvLayer conv(2, 3, 3, lr);
    ReluLayer relu;
    PoolingLayer pool(2, 2);

    size_t flattened_size = 13 * 13 * 2;
    size_t num_classes = 10;
    DenseLayer dense(flattened_size, num_classes, lr);
    SoftmaxLayer softmax; // <- ¡Nueva Instancia de la Capa Softmax!

    // 3. FLUJO HACIA ADELANTE (Forward)
    std::cout << "\n Procesando imagen (Forward)..." << std::endl;
    Matrix feature_maps = conv.forward(input_image);
    Matrix activated_maps = relu.forward(feature_maps);
    Matrix reduced_maps = pool.forward(activated_maps);
    Matrix raw_outputs = dense.forward(reduced_maps);
    Matrix probabilities = softmax.forward(raw_outputs); // <- ¡La salida densa se convierte en probabilidad!

    std::cout << "-> Probabilidades calculadas por la red para cada digito:" << std::endl;
    // Configuramos la consola para mostrar los decimales fijos de forma limpia
    std::cout << std::fixed << std::setprecision(2);
    for (size_t i = 0; i < num_classes; ++i) {
        std::cout << "   Digito [" << i << "]: " << (probabilities.at(i, 0, 0) * 100.0) << "%" << std::endl;
    }

    // 4. FLUJO HACIA ATRAS (Backward - Entrenamiento con un objetivo real)
    std::cout << "\n Calculando error respecto al objetivo y entrenando (Backward)..." << std::endl;

    // Creamos la matriz con la respuesta correcta (Target). 
    // Supongamos que la imagen representa el numero 5, por ende el digito 5 tiene 100% (1.0) y los demas 0% (0.0).
    Matrix target(num_classes, 1, 1);
    target.at(5, 0, 0) = 1.0;

    // En SoftmaxLayer, el backward simplemente resta (Probabilidades_Obtenidas - Target_Real)
    Matrix softmax_grad = softmax.backward(target);

    // El gradiente del error viaja de regreso hacia la primera capa
    Matrix dense_grad = dense.backward(softmax_grad);
    Matrix pool_grad = pool.backward(dense_grad);
    Matrix relu_grad = relu.backward(pool_grad);
    Matrix conv_grad = conv.backward(relu_grad);

    std::cout << "-> ¡Flujo completo con Softmax terminado con exito! Pesos corregidos.\n";
    return 0;
}


 

// Ejecutar programa: Ctrl + F5 o menú Depurar > Iniciar sin depurar
// Depurar programa: F5 o menú Depurar > Iniciar depuración

// Sugerencias para primeros pasos: 1. Use la ventana del Explorador de soluciones para agregar y administrar archivos
//   2. Use la ventana de Team Explorer para conectar con el control de código fuente
//   3. Use la ventana de salida para ver la salida de compilación y otros mensajes
//   4. Use la ventana Lista de errores para ver los errores
//   5. Vaya a Proyecto > Agregar nuevo elemento para crear nuevos archivos de código, o a Proyecto > Agregar elemento existente para agregar archivos de código existentes al proyecto
//   6. En el futuro, para volver a abrir este proyecto, vaya a Archivo > Abrir > Proyecto y seleccione el archivo .sln
