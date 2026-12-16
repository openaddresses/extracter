// Build: c++ -std=c++17 example.cpp -I. -L../../rust/target/release -laddressparser -o example
// Run:   ./example ../../model.bin "10 Downing Street, London SW1A 2AA"
#include <iostream>

#include "addressparser.hpp"

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cerr << "usage: example MODEL.bin ADDRESS...\n";
        return 2;
    }
    try {
        addressparser::Parser parser(argv[1]);
        for (int i = 2; i < argc; i++) {
            std::cout << argv[i] << "\n";
            for (const auto &c : parser.parse_normalized(argv[i], "", ""))
                std::cout << "  " << c.label << " = " << c.value << "  [" << c.start << ", " << c.end << ")"
                          << (c.normalized != c.value ? "  -> " + c.normalized : "") << "\n";
        }
    } catch (const addressparser::Error &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
