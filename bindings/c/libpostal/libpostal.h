/*
 * libpostal-compatible parser interface, implemented by libaddressparser.
 *
 * Code written against libpostal's address parser can switch by compiling with
 * -I<repo>/bindings/c (so <libpostal/libpostal.h> resolves here) and linking
 * -laddressparser instead of -lpostal:
 *
 *   libpostal_setup();
 *   libpostal_setup_parser();   // loads $ADDRESSPARSER_MODEL or ~/.local/share/addressparser/model.bin
 *   libpostal_address_parser_options_t opts = libpostal_get_address_parser_default_options();
 *   libpostal_address_parser_response_t *r = libpostal_parse_address("10 Downing St, London", opts);
 *   for (size_t i = 0; i < r->num_components; i++)
 *       printf("%s: %s\n", r->labels[i], r->components[i]);
 *   libpostal_address_parser_response_destroy(r);
 *   libpostal_teardown_parser();
 *   libpostal_teardown();
 *
 * Values are lowercased with whitespace collapsed, and labels use libpostal's names (house,
 * house_number, road, unit, suburb, city, state, postcode, country), as libpostal returns them.
 * Only the parser is provided: expand_address, the language classifier and the other
 * libpostal modules are not. Options are accepted and ignored (the model is multilingual).
 * libpostal_setup_parser_datadir(dir) loads dir/model.bin.
 */
#ifndef LIBPOSTAL_H
#define LIBPOSTAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LIBPOSTAL_EXPORT
#define LIBPOSTAL_EXPORT
#endif

typedef struct libpostal_address_parser_response {
    size_t num_components;
    char **components;
    char **labels;
} libpostal_address_parser_response_t;

typedef libpostal_address_parser_response_t libpostal_parsed_address_components_t;

typedef struct libpostal_address_parser_options {
    char *language;
    char *country;
} libpostal_address_parser_options_t;

LIBPOSTAL_EXPORT bool libpostal_setup(void);
LIBPOSTAL_EXPORT bool libpostal_setup_datadir(char *datadir);
LIBPOSTAL_EXPORT void libpostal_teardown(void);

LIBPOSTAL_EXPORT bool libpostal_setup_parser(void);
LIBPOSTAL_EXPORT bool libpostal_setup_parser_datadir(char *datadir);
LIBPOSTAL_EXPORT void libpostal_teardown_parser(void);

LIBPOSTAL_EXPORT libpostal_address_parser_options_t libpostal_get_address_parser_default_options(void);
LIBPOSTAL_EXPORT libpostal_address_parser_response_t *libpostal_parse_address(char *address, libpostal_address_parser_options_t options);
LIBPOSTAL_EXPORT void libpostal_address_parser_response_destroy(libpostal_address_parser_response_t *self);

#ifdef __cplusplus
}
#endif

#endif /* LIBPOSTAL_H */
