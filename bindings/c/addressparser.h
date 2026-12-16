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
 * ap_result_normalize / ap_normalize_value expand street, unit and region abbreviations.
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
typedef struct ApMatches ap_matches;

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

/* One address or phone number found by ap_extract. Strings and components are owned
 * by the ap_matches; read components with ap_result_len/ap_result_get, don't free them. */
typedef struct {
    const char *kind;   /* "address" or "phone" */
    const char *text;   /* the matched input text */
    size_t start;       /* offsets into the input in Unicode code points */
    size_t end;
    size_t start_byte;  /* offsets into the input in UTF-8 bytes */
    size_t end_byte;
    float score;        /* address score; -1 for phone matches */
    const ap_result *components;  /* offsets into the whole input */
} ap_match;

/* Find addresses and phone numbers anywhere in a long text (a web page, an email).
 * Address matches scoring below min_score are dropped (0.5 is a good default).
 * Release with ap_matches_free. */
ap_matches *ap_extract(const ap_parser *p, const char *text, size_t len, float min_score);
size_t ap_matches_len(const ap_matches *m);
ap_match ap_matches_get(const ap_matches *m, size_t i);
void ap_matches_free(ap_matches *m);
size_t ap_result_len(const ap_result *r);
/* Component i in input order; strings stay valid until ap_result_free. */
ap_component ap_result_get(const ap_result *r, size_t i);
void ap_result_free(ap_result *r);

/* Expand abbreviations in the street, unit and region values of a parse result: a new result
 * with the same labels and offsets whose values are normalized ("N Main St" -> "North Main
 * Street", "Hauptstr." -> "Hauptstraße", "CA" -> "California"). lang (a code, or several
 * separated by commas) and country (a code like "US" or a name like "Deutschland") may be NULL;
 * the country then comes from a country component, else the language is guessed from the words.
 * Release with ap_result_free. */
ap_result *ap_result_normalize(const ap_result *r, const char *lang, const char *country);

/* Normalize one value on its own. label is "street", "unit" or "region" (any other label comes
 * back unchanged); lang and country as above; postcode (or NULL) helps pick the country of an
 * ambiguous region code. Release the returned string with ap_string_free. */
char *ap_normalize_value(const char *label, const char *text, size_t len, const char *lang,
                         const char *country, const char *postcode);

void ap_string_free(char *s);

#ifdef __cplusplus
}
#endif

#endif /* ADDRESSPARSER_H */
