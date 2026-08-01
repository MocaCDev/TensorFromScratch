#include <iostream>
//#include <concepts>
//#include <type_traits>
#include "backend/tensor.hpp"

template<typename T>
    requires (
        std::same_as<T, int> ||
        std::same_as<T, float>
    )
T test() {
    return (T)1;
}

int main(int args, char *argv[])
{
    Tensor<float> tensor = create_tensor<float>(27, -1);
    set_value<float>(&tensor, 2.0, 22, -1);
    display_tensor(tensor);
    Tensor<float> oh = one_hot(tensor, 27);
    display_tensor(oh);
    //
    /*print_dimensions(tensor);
    display_tensor(tensor);
    struct TensorDimensions td = get_tensor_dimensions(tensor);
    printf("Dimensions: %d, Columns: %d\n", td._dims, td.columns);

    for(uint32_t i = 0; i < td._dims - 1; i++)
        printf("%d\n", td.dims[i]);*/
    return 0;
}
