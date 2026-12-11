package org.openaddresses.addressparser;

import java.util.List;

/** An address or phone number found by {@link AddressParser#extract}. */
public final class Match {
    /** "address" or "phone" */
    public final String kind;
    /** The input text matched: {@code input.substring(start, end)}. */
    public final String text;
    /** Offsets into the input as Java {@code String} (UTF-16) indices. */
    public final int start, end;
    /** Address score, or null for phone numbers. */
    public final Float score;
    /** Components, with offsets into the whole input. */
    public final List<Component> components;

    Match(String kind, String text, int start, int end, Float score, List<Component> components) {
        this.kind = kind;
        this.text = text;
        this.start = start;
        this.end = end;
        this.score = score;
        this.components = components;
    }

    @Override
    public String toString() {
        return kind + ": " + text + " " + components;
    }
}
