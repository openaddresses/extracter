package org.openaddresses.addressparser.postal;

/** Same shape as jpostal's ParserOptions. Language and country are accepted and ignored. */
public class ParserOptions {
    private final String language;
    private final String country;

    ParserOptions(Builder b) {
        this.language = b.language;
        this.country = b.country;
    }

    public String getLanguage() {
        return language;
    }

    public String getCountry() {
        return country;
    }

    public static class Builder {
        private String language;
        private String country;

        public Builder language(String language) {
            this.language = language;
            return this;
        }

        public Builder country(String country) {
            this.country = country;
            return this;
        }

        public ParserOptions build() {
            return new ParserOptions(this);
        }
    }
}
