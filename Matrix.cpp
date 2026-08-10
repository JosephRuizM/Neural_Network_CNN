#include "Matrix.h"
#include <stdexcept>
Matrix::Matrix(size_t rows, size_t columns, size_t channels)
    : row_count(rows), col_count(columns), channel_count(channels) {

    if (rows == 0 || columns == 0 || channels == 0) {
        throw std::invalid_argument("Matrix dimensions must be greater than zero.");
    }

    memory_buffer.resize(rows * columns * channels, 0.0);
}


double& Matrix::at(size_t row, size_t column, size_t channel) {
    if (row >= row_count || column >= col_count || channel >= channel_count) {
        throw std::out_of_range("Matrix index out of bounds.");
    }
    return memory_buffer[(channel * row_count * col_count) + (row * col_count) + column];
}


const double& Matrix::at(size_t row, size_t column, size_t channel) const {
    if (row >= row_count || column >= col_count || channel >= channel_count) {
        throw std::out_of_range("Matrix index out of bounds.");
    }
    return memory_buffer[(channel * row_count * col_count) + (row * col_count) + column];
}


size_t Matrix::get_row_count() const
{ 
    return row_count; 
}
size_t Matrix::get_column_count() const 
{
    return col_count;
}
size_t Matrix::get_channel_count() const 
{
    return channel_count;
}

const std::vector<double>& Matrix::get_data() const
{
    return memory_buffer; 
}

