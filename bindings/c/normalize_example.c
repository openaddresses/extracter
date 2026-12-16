/* Parse an address and print its normalized street, unit and region.
 * cc -o normalize bindings/c/normalize_example.c -Ibindings/c -Lrust/target/release -laddressparser
 * ./normalize model.bin "221B N Baker St. Apt 4B, Sacramento, CA 95814" [US] */
#include <stdio.h>
#include <string.h>
#include "addressparser.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.bin address [country]\n", argv[0]); return 2; }
    char *err = NULL;
    ap_parser *p = ap_parser_open(argv[1], &err);
    if (!p) { fprintf(stderr, "%s\n", err); ap_string_free(err); return 1; }
    ap_result *r = ap_parse(p, argv[2], strlen(argv[2]));
    ap_result *n = ap_result_normalize(r, NULL, argc > 3 ? argv[3] : NULL);
    for (size_t i = 0; i < ap_result_len(r); i++) {
        ap_component c = ap_result_get(r, i), x = ap_result_get(n, i);
        printf("%-13s %-20s -> %s\n", c.label, c.value, x.value);
    }
    ap_result_free(n);
    ap_result_free(r);
    ap_parser_free(p);
    /* a value on its own needs no model */
    char *s = ap_normalize_value("street", "Hauptstr.", 9, NULL, "DE", NULL);
    printf("Hauptstr. -> %s\n", s);
    ap_string_free(s);
    return 0;
}
