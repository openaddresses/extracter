/*
 * addressparser: split a postal address into labelled components.
 *
 * C interface to the Rust runtime (rust/src/capi.rs). Link against
 * libaddressparser (.so/.dylib/.dll or the static .a) built with
 *   cargo build --release --manifest-path rust/Cargo.toml
 *
 *   char *err = NULL;
 *   ap_parser *p = ap_parser_open("model.bin", &err);
 *   if (!p) { fprintf(stderr, "%s\n", err); ap_string_free(err); return 1; }
 *   const char *s = "1600 Pennsylvania Ave NW, Washington, DC 20500";
 *   ap_result *r = ap_parse(p, s, strlen(s));
 *   for (size_t i = 0; i < ap_result_len(r); i++) {
 *       ap_component c = ap_result_get(r, i);
 *       printf("%s = %s\n", c.label, c.value);
 *   }
 *   ap_result_free(r);
 *   ap_parser_free(p);
 *
 * A parser is immutable once loaded and may be shared between threads.
 * Labels: name, house_number, street, unit, district, city, region, postcode, country.
 */
#ifndef ADDRESSPARSER_H
#define ADDRESSPARSER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ApParser ap_parser;
typedef struct ApResult ap_result;

typedef struct {
    const char *label;  /* NUL-terminated, owned by the result */
    const char *value;  /* the input text this component covers, UTF-8 */
    size_t start;       /* offsets into the input in Unicode code points */
    size_t end;
    size_t start_byte;  /* offsets into the input in UTF-8 bytes */
    size_t end_byte;
} ap_component;

/* Library version, e.g. "0.1.0". Static; do not free. */
const char *ap_version(void);

/* Load a model. On failure return NULL and, if err != NULL, set *err to a
 * message to release with ap_string_free. */
ap_parser *ap_parser_open(const char *path, char **err);
ap_parser *ap_parser_from_bytes(const uint8_t *data, size_t len, char **err);
void ap_parser_free(ap_parser *p);

/* Parse len bytes of UTF-8 (need not be NUL-terminated). Release with ap_result_free. */
ap_result *ap_parse(const ap_parser *p, const char *text, size_t len);

/* Probability (0..1) that the text contains an address, or -1 if the model has no
 * address-score head. Words that are not part of an address are also left out of
 * ap_parse results. */
float ap_address_score(const ap_parser *p, const char *text, size_t len);
size_t ap_result_len(const ap_result *r);
/* Component i in input order; strings stay valid until ap_result_free. */
ap_component ap_result_get(const ap_result *r, size_t i);
void ap_result_free(ap_result *r);

void ap_string_free(char *s);

#ifdef __cplusplus
}
#endif

#endif /* ADDRESSPARSER_H */
