#pragma once
#include <vector>
#include <stdexcept>
class Matrix{
private:
	size_t row_count;
	size_t col_count;
	size_t channel_count;
	std::vector<double>memory_buffer;
public:
	Matrix(size_t rows, size_t columns, size_t channels);
	double& at(size_t row, size_t column, size_t channel);
	const double& at(size_t row, size_t column, size_t channel) const;
	size_t get_row_count()const;
	size_t get_column_count()const;
	size_t get_channel_count() const;
	const std::vector<double>& get_data()const;
};

