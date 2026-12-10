/* The usual libpostal parser example, unchanged; build it against addressparser with
 *   cc libpostal_example.c -Ibindings/c -Lrust/target/release -laddressparser */
#include <stdio.h>
#include <stdlib.h>
#include <libpostal/libpostal.h>

int main(int argc, char **argv) {
    if (!libpostal_setup() || !libpostal_setup_parser()) {
        exit(EXIT_FAILURE);
    }
    libpostal_address_parser_options_t options = libpostal_get_address_parser_default_options();
    char *address = argc > 1 ? argv[1] : "781 Franklin Ave Crown Heights Brooklyn NYC NY 11216 USA";
    libpostal_address_parser_response_t *parsed = libpostal_parse_address(address, options);
    for (size_t i = 0; i < parsed->num_components; i++) {
        printf("%s: %s\n", parsed->labels[i], parsed->components[i]);
    }
    libpostal_address_parser_response_destroy(parsed);
    libpostal_teardown_parser();
    libpostal_teardown();
}
