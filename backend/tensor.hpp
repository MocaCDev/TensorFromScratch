#ifndef TENSOR_H
#define TENSOR_H

#include <cstdint>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <concepts>
#include <type_traits>

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
struct _TensorRow
{
    struct _TensorRow<T> *internal_rows;
    uint32_t _internal_rows;

    /* `data` will be the "columns". */
    T *data;
    uint32_t _columns;
};

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
struct Tensor
{
    struct _TensorRow<T> *rows;
    uint32_t _rows;
};

/* --- HELPER: Recursive Memory Allocator --- */
template<typename T>
void allocate_rows_recursive(
    struct _TensorRow<T>* rows,
    uint32_t num_rows,
    uint32_t* dims,
    uint8_t current_dim,
    uint8_t total_dims) 
{
    for (uint32_t i = 0; i < num_rows; i++) 
    {
        if (current_dim == total_dims - 1) 
        {
            // We reached the final dimension, allocate the actual columns
            rows[i].data = static_cast<T*>(calloc(dims[current_dim], sizeof(T)));
            rows[i]._columns = dims[current_dim];
            rows[i].internal_rows = nullptr;
        } 
        else 
        {
            // Internal tree node, allocate the next level of rows
            rows[i].internal_rows = static_cast<struct _TensorRow<T>*>(
                calloc(dims[current_dim], sizeof(struct _TensorRow<T>))
            );
            rows[i]._internal_rows = dims[current_dim];
            
            // Recurse to populate these newly allocated rows
            allocate_rows_recursive(rows[i].internal_rows, dims[current_dim], dims, current_dim + 1, total_dims);
        }
    }
}

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
Tensor<T> create_tensor(uint32_t dim1, ...)
{
    Tensor<T> tensor;
    
    va_list args;
    va_start(args, dim1);

    uint32_t *dims = static_cast<uint32_t*>(calloc(9, sizeof(*dims)));
    uint8_t idx = 0;

    while (true) {
        int next = va_arg(args, int);
        
        if (next == -1)
            break; 

        dims[idx] = next;
        idx++;
    }

    tensor.rows = static_cast<struct _TensorRow<T>*>(calloc(dim1, sizeof(*tensor.rows)));
    tensor._rows = dim1;

    // Recursively build out the tree dimensions
    if (idx > 0) allocate_rows_recursive(tensor.rows, dim1, dims, 0, idx);
    else
    {
        // 1-Dimensional Array Edge Case
        tensor.rows[0].internal_rows = nullptr;
        tensor._rows = 0; 
        
        tensor.rows[0].data = static_cast<T*>(calloc(dim1, sizeof(T)));
        tensor.rows[0]._columns = dim1;
        memset(tensor.rows[0].data, 0, dim1 * sizeof(T));
    }

    free(dims);
    va_end(args);

    return tensor;
}

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
void print_dimensions(Tensor<T> tensor)
{
    uint32_t *dims = static_cast<uint32_t *>(calloc(9, sizeof(*dims)));
    uint8_t idx = 1;
    struct _TensorRow<T> *current = tensor.rows;
    dims[0] = tensor._rows;

    if (current != nullptr) {
        while(current->internal_rows != nullptr)
        {
            dims[idx] = current->_internal_rows;
            idx++;
            current = current->internal_rows;
        }
    }

    printf("tensor.shape(");
    if(idx == 1)
    {
        if(dims[0] == 0 && current != nullptr)
            printf("%d,)\n", current->_columns);
        else if (current != nullptr)
            printf("%d, %d)\n", dims[0], current->_columns);
    }
    else
    {
        for(uint8_t i = 0; i < idx; i++)
            printf("%d, ", dims[i]);
        if (current != nullptr) printf("%d)\n", current->_columns);
    }
    free(dims);
}

struct TensorDimensions
{
    uint32_t *dims; // the dimensions
    uint32_t columns;
    uint32_t _dims; // the # of dimensions
};

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
struct TensorDimensions get_tensor_dimensions(Tensor<T> tensor)
{
    struct TensorDimensions tensor_dimensions = { ._dims = 0 };
    tensor_dimensions.dims = static_cast<uint32_t *>(
        calloc(9, sizeof(uint32_t))
    );

    tensor_dimensions.dims[0] = tensor._rows;
    tensor_dimensions._dims++;

    if(tensor._rows == 0)
    {
        tensor_dimensions.columns = tensor.rows->_columns;
        return tensor_dimensions;
    }

    struct _TensorRow<T> *current = tensor.rows;
    uint32_t idx = 1;

    if (current != nullptr) {
        tensor_dimensions._dims++;
        while(current->internal_rows != nullptr)
        {
            tensor_dimensions.dims[idx] = current->_internal_rows;
            tensor_dimensions._dims++;

            idx++;
            current = current->internal_rows;
        }
    }

    tensor_dimensions.columns = current->_columns;
    tensor_dimensions.dims = static_cast<uint32_t *>(
        realloc(tensor_dimensions.dims, tensor_dimensions._dims * sizeof(uint32_t))
    );

    return tensor_dimensions;
}

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
bool set_value(Tensor<T> *tensor, T data, uint32_t dim1, ...)
{
    struct TensorDimensions tensor_dimensions = get_tensor_dimensions(*tensor);

    va_list args;
    va_start(args, dim1);

    uint32_t *indexes = static_cast<uint32_t *>(
        calloc(9, sizeof(uint32_t))
    );
    indexes[0] = dim1;
    uint32_t _indexes = 1;

    while(true)
    {
        int next = va_arg(args, int);
        
        if (next == -1)
            break; 

        indexes[_indexes] = next;
        _indexes++;
    }

    /* The user must index into the tensor such that
     * the final index has columns.
     * */ 
    if(_indexes < tensor_dimensions._dims)
        return false;

    uint32_t idx = 1;
    struct _TensorRow<T> *current = &tensor->rows[indexes[0]];

    if(_indexes - idx == 1 || _indexes - idx == 0)
    {
        current = &tensor->rows[0]; 

        /* 2d tensor. */
        if(indexes[_indexes - 1] > current->_columns)
            return false;

        current->data[indexes[_indexes - 1]] = static_cast<T>(data);
    } else
    {
        /* Multi-dimensional tensor. */
        for(uint32_t i = 1; i < _indexes - 1; i++)
        {
            if(indexes[i] >= current->_internal_rows)
                return false;

            current = &current->internal_rows[indexes[i]];
        }

        if(indexes[_indexes - 1] > current->_columns)
            return false;

        current->data[indexes[_indexes - 1]] = static_cast<T>(data);
    }
    
    va_end(args);

    return true;
}

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
struct Tensor<T> one_hot(Tensor<T> input_tensor, uint32_t num_classes = 0)
{
    Tensor<T> one_hot_tensor;

    /* First, fine how many columns the `input_tensor` has.
     * */
    struct TensorDimensions td = get_tensor_dimensions(input_tensor);
    uint32_t rows_for_one_hot = td.columns;

    /* If `num_classes` is zero, find the greatest value from the `input_tensor`
     * data.
     * */
    if(num_classes == 0)
    {
        //uint32_t dim = 0;
        constexpr auto max_value = [](
            auto& self,
            struct _TensorRow<T> tensor_row,
            uint32_t dim, uint32_t total_dims) -> uint32_t
        {
            // Base Case: We are at the deepest dimension, scan raw data elements
            if (total_dims == 0 || dim == total_dims - 1)
            {
                uint32_t max = tensor_row.data[0];
                for (uint32_t i = 0; i < tensor_row._columns; i++)
                {
                    if (tensor_row.data[i] > max)
                        max = tensor_row.data[i];
                }
                return max;
            } 
            // Recursive Case: We are at a higher dimension, scan all child rows recursively
            else 
            {
                // 1. Kick off the search with the first sub-row's recursive result
                uint32_t global_max = self(self, tensor_row.internal_rows[0], dim + 1, total_dims);
        
                // 2. Loop through all remaining child rows at this level
                for (uint32_t i = 1; i < tensor_row._internal_rows; i++)
                {
                    uint32_t current_row_max = self(self, tensor_row.internal_rows[i], dim + 1, total_dims);
                    if (current_row_max > global_max)
                    {
                        global_max = current_row_max;
                    }
                }
                return global_max;
            }
        };

        /* `td._dims - 1` due to the fact `_dims` accounts for the `columns`.
         * */
        num_classes = max_value(max_value, *input_tensor.rows, 0, td._dims -1);

        /* If `num_classes` is STILL zero, we will set it to one. */
        if(num_classes == 0)
            num_classes = 1;
    }

    one_hot_tensor.rows = static_cast<struct _TensorRow<T> *>(
        calloc(rows_for_one_hot, sizeof(struct _TensorRow<T>))
    );
    one_hot_tensor._rows = rows_for_one_hot;
    uint32_t idx = 0;

    for(uint32_t row = 0; row < rows_for_one_hot; row++)
    {
        one_hot_tensor.rows[row]._columns = num_classes;
        one_hot_tensor.rows[row].data = static_cast<T*>(
            calloc(num_classes, sizeof(T))
        );

        if(input_tensor.rows[0].data[idx] > 0)
            one_hot_tensor.rows[row].data[static_cast<int>(input_tensor.rows[0].data[idx]) - 1] = 1;

        idx++;
    }

    return one_hot_tensor;
}

template<typename T>
void print_tensor_recursive(const struct _TensorRow<T>* rows, uint32_t count) 
{
    printf("[");
    for (uint32_t i = 0; i < count; i++) 
    {
        if (rows[i].internal_rows != nullptr) 
        {
            // Internal node: go deeper
            print_tensor_recursive(rows[i].internal_rows, rows[i]._internal_rows);
        } 
        else if (rows[i].data != nullptr) 
        {
            // Leaf node: print columns
            printf("[");
            for (uint32_t j = 0; j < rows[i]._columns; j++) 
            {
                if constexpr (std::is_same_v<T, uint32_t>) {
                    printf("%d", rows[i].data[j]);
                } else {
                    printf("%.4f", rows[i].data[j]);
                }
                
                if (j < rows[i]._columns - 1) printf(", ");
            }
            printf("]");
        }
        
        if (i < count - 1) printf(",\n ");
    }
    printf("]");
}

template<typename T = uint32_t>
    requires (
        std::same_as<T, uint32_t> ||
        std::same_as<T, float>
    )
void display_tensor(Tensor<T> tensor)
{
    printf("tensor(");
    if (tensor._rows > 0 && tensor.rows != nullptr) {
        // N-Dimensional Case
        print_tensor_recursive(tensor.rows, tensor._rows);
    } else if (tensor.rows != nullptr && tensor.rows[0].data != nullptr) {
        // 1-Dimensional Edge Case (Flat Column)
        printf("[");
        for (uint32_t j = 0; j < tensor.rows[0]._columns; j++) {
            if constexpr (std::is_same_v<T, uint32_t>) {
                printf("%d", tensor.rows[0].data[j]);
            } else {
                printf("%.4f", tensor.rows[0].data[j]);
            }
            if (j < tensor.rows[0]._columns - 1) printf(", ");
        }
        printf("]");
    } else {
        printf("[]");
    }
    printf(")\n");
}

#endif
