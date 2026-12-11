/* Print the addresses and phone numbers in a text file.
 * cc -o extract bindings/c/extract_example.c -Ibindings/c -Lrust/target/release -laddressparser
 * ./extract model.bin page.txt */
#include <stdio.h>
#include <stdlib.h>
#include "addressparser.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.bin file.txt\n", argv[0]); return 2; }
    char *err = NULL;
    ap_parser *p = ap_parser_open(argv[1], &err);
    if (!p) { fprintf(stderr, "%s\n", err); ap_string_free(err); return 1; }
    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    rewind(f);
    char *text = malloc(len > 0 ? len : 1);
    if (fread(text, 1, len, f) != (size_t)len) { perror("read"); return 1; }
    fclose(f);

    ap_matches *ms = ap_extract(p, text, len, 0.5f);
    for (size_t i = 0; i < ap_matches_len(ms); i++) {
        ap_match m = ap_matches_get(ms, i);
        printf("%s at bytes %zu-%zu", m.kind, m.start_byte, m.end_byte);
        if (m.score >= 0) printf(" (score %.2f)", m.score);
        printf("\n");
        for (size_t j = 0; j < ap_result_len(m.components); j++) {
            ap_component c = ap_result_get(m.components, j);
            printf("  %s: %s\n", c.label, c.value);
        }
    }
    ap_matches_free(ms);
    free(text);
    ap_parser_free(p);
    return 0;
}
