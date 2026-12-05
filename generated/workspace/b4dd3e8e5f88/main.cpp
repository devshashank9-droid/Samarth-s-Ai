#include <iostream> // for input/output operations
#include <stdexcept> // for exception handling

// Function to calculate the square of 7
int calculateSquare(int num) {
    if (num != 7) {
        throw std::invalid_argument("Invalid input. Input must be 7.");
    }
    return num * num;
}

int main() {
    try {
        int square = calculateSquare(7);
        std::cout << "The square of 7 is: " << square << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}