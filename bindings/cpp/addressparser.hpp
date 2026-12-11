// addressparser: header-only C++17 wrapper over the C interface (bindings/c/addressparser.h).
//
//   #include "addressparser.hpp"
//   addressparser::Parser parser("model.bin");
//   for (const auto &c : parser.parse("10 Downing Street, London SW1A 2AA"))
//       std::cout << c.label << " = " << c.value << "\n";
//   auto fields = parser.parse_map("10 Downing Street, London SW1A 2AA");  // label -> value
//
// Link with -laddressparser. A Parser is thread-safe to share; it is move-only.
#pragma once

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../c/addressparser.h"

namespace addressparser {

struct Component {
    std::string label;  // name, house_number, street, unit, district, city, region, postcode, country
    std::string value;  // the input text it covers
    size_t start, end;            // offsets into the input in Unicode code points
    size_t start_byte, end_byte;  // offsets into the input in UTF-8 bytes
};

class Error : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// An address or phone number found by Parser::extract.
struct Match {
    std::string kind;  // "address" or "phone"
    std::string text;
    size_t start, end;            // offsets into the input in Unicode code points
    size_t start_byte, end_byte;  // offsets into the input in UTF-8 bytes
    std::optional<float> score;   // address score; empty for phone numbers
    std::vector<Component> components;  // offsets into the whole input
};

class Parser {
  public:
    explicit Parser(const std::string &model_path) : p_(check(ap_parser_open(model_path.c_str(), &err_))) {}

    static Parser from_bytes(const void *data, size_t len) {
        char *err = nullptr;
        ap_parser *p = ap_parser_from_bytes(static_cast<const uint8_t *>(data), len, &err);
        return Parser(p, err);
    }

    Parser(Parser &&o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
    Parser &operator=(Parser &&o) noexcept {
        if (this != &o) {
            ap_parser_free(p_);
            p_ = std::exchange(o.p_, nullptr);
        }
        return *this;
    }
    Parser(const Parser &) = delete;
    Parser &operator=(const Parser &) = delete;
    ~Parser() { ap_parser_free(p_); }

    // Components in input order.
    std::vector<Component> parse(std::string_view text) const {
        ap_result *r = ap_parse(p_, text.data(), text.size());
        std::vector<Component> out;
        size_t n = ap_result_len(r);
        out.reserve(n);
        for (size_t i = 0; i < n; i++) {
            ap_component c = ap_result_get(r, i);
            out.push_back({c.label, c.value, c.start, c.end, c.start_byte, c.end_byte});
        }
        ap_result_free(r);
        return out;
    }

    // label -> value; if a label repeats, values are joined with a space.
    std::map<std::string, std::string> parse_map(std::string_view text) const {
        std::map<std::string, std::string> m;
        for (auto &c : parse(text)) {
            auto [it, fresh] = m.emplace(c.label, c.value);
            if (!fresh) it->second += " " + c.value;
        }
        return m;
    }

    // Probability (0..1) that the text contains an address; empty if the model has no
    // address-score head. Words that are not part of an address are also left out of parse().
    std::optional<float> address_score(std::string_view text) const {
        float s = ap_address_score(p_, text.data(), text.size());
        if (s < 0) return std::nullopt;
        return s;
    }

    // Addresses and phone numbers found anywhere in a long text (a web page, an email),
    // in order. Address matches scoring below min_score are dropped.
    std::vector<Match> extract(std::string_view text, float min_score = 0.5f) const {
        ap_matches *ms = ap_extract(p_, text.data(), text.size(), min_score);
        std::vector<Match> out;
        size_t n = ap_matches_len(ms);
        out.reserve(n);
        for (size_t i = 0; i < n; i++) {
            ap_match m = ap_matches_get(ms, i);
            Match x{m.kind, m.text, m.start, m.end, m.start_byte, m.end_byte, std::nullopt, {}};
            if (m.score >= 0) x.score = m.score;
            size_t k = ap_result_len(m.components);
            for (size_t j = 0; j < k; j++) {
                ap_component c = ap_result_get(m.components, j);
                x.components.push_back({c.label, c.value, c.start, c.end, c.start_byte, c.end_byte});
            }
            out.push_back(std::move(x));
        }
        ap_matches_free(ms);
        return out;
    }

    static std::string version() { return ap_version(); }

  private:
    Parser(ap_parser *p, char *err) : err_(err), p_(check(p)) {}

    ap_parser *check(ap_parser *p) {
        if (!p) {
            std::string msg = err_ ? err_ : "failed to load model";
            ap_string_free(err_);
            throw Error(msg);
        }
        return p;
    }

    char *err_ = nullptr;
    ap_parser *p_ = nullptr;
};

}  // namespace addressparser
