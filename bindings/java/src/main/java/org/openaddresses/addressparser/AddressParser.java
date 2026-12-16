package org.openaddresses.addressparser;

import com.sun.jna.Library;
import com.sun.jna.Memory;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import com.sun.jna.Structure;
import com.sun.jna.ptr.PointerByReference;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Splits a postal address into labelled components.
 *
 * <pre>{@code
 * try (AddressParser parser = AddressParser.open("model.bin")) {
 *     for (Component c : parser.parse("10 Downing Street, London SW1A 2AA"))
 *         System.out.println(c.label + " = " + c.value);
 *     Map<String, String> fields = parser.parseMap("10 Downing Street, London SW1A 2AA");
 * }
 * }</pre>
 *
 * <p>Needs the native library (libaddressparser.so / .dylib / addressparser.dll) on
 * {@code jna.library.path} or the system library path. An instance is thread-safe.
 */
public final class AddressParser implements AutoCloseable {

    /** Raw C interface (bindings/c/addressparser.h). */
    interface Lib extends Library {
        Lib INSTANCE = Native.load("addressparser", Lib.class);

        String ap_version();
        Pointer ap_parser_open(String path, PointerByReference err);
        Pointer ap_parser_from_bytes(byte[] data, long len, PointerByReference err);
        void ap_parser_free(Pointer p);
        Pointer ap_parse(Pointer p, Pointer text, long len);
        float ap_address_score(Pointer p, Pointer text, long len);
        Pointer ap_extract(Pointer p, Pointer text, long len, float minScore);
        long ap_matches_len(Pointer m);
        ApMatch.ByValue ap_matches_get(Pointer m, long i);
        void ap_matches_free(Pointer m);
        long ap_result_len(Pointer r);
        ApComponent.ByValue ap_result_get(Pointer r, long i);
        void ap_result_free(Pointer r);
        void ap_string_free(Pointer s);
        Pointer ap_result_normalize(Pointer r, String lang, String country);
        Pointer ap_normalize_value(String label, Pointer text, long len, String lang, String country, String postcode);
    }

    @Structure.FieldOrder({"label", "value", "start", "end", "start_byte", "end_byte"})
    public static class ApComponent extends Structure {
        public Pointer label, value;
        public long start, end, start_byte, end_byte;  // size_t (64-bit platforms)

        public static class ByValue extends ApComponent implements Structure.ByValue {}
    }

    @Structure.FieldOrder({"kind", "text", "start", "end", "start_byte", "end_byte", "score", "components"})
    public static class ApMatch extends Structure {
        public Pointer kind, text;
        public long start, end, start_byte, end_byte;  // size_t (64-bit platforms)
        public float score;
        public Pointer components;

        public static class ByValue extends ApMatch implements Structure.ByValue {}
    }

    private Pointer handle;

    private AddressParser(Pointer handle) {
        this.handle = handle;
    }

    private static AddressParser check(Pointer p, PointerByReference err) {
        if (p == null) {
            Pointer e = err.getValue();
            String msg = e == null ? "failed to load model" : e.getString(0, "UTF-8");
            if (e != null) Lib.INSTANCE.ap_string_free(e);
            throw new IllegalArgumentException("addressparser: " + msg);
        }
        return new AddressParser(p);
    }

    /** Load a model.bin from disk. */
    public static AddressParser open(String path) {
        PointerByReference err = new PointerByReference();
        return check(Lib.INSTANCE.ap_parser_open(path, err), err);
    }

    /** Load a model from bytes (copied). */
    public static AddressParser fromBytes(byte[] model) {
        PointerByReference err = new PointerByReference();
        return check(Lib.INSTANCE.ap_parser_from_bytes(model, model.length, err), err);
    }

    /** Native library version. */
    public static String version() {
        return Lib.INSTANCE.ap_version();
    }

    /** Components of an address, in input order. */
    public List<Component> parse(String text) {
        Pointer h;
        synchronized (this) {
            if (handle == null) throw new IllegalStateException("AddressParser is closed");
            h = handle;
        }
        byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
        Memory buf = new Memory(Math.max(1, utf8.length));
        buf.write(0, utf8, 0, utf8.length);
        Pointer r = Lib.INSTANCE.ap_parse(h, buf, utf8.length);
        try {
            int n = (int) Lib.INSTANCE.ap_result_len(r);
            if (n == 0) return Collections.emptyList();
            List<Component> out = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                ApComponent c = Lib.INSTANCE.ap_result_get(r, i);
                // code point offsets -> UTF-16 indices
                int s = text.offsetByCodePoints(0, (int) c.start);
                int e = text.offsetByCodePoints(s, (int) (c.end - c.start));
                out.add(new Component(c.label.getString(0, "UTF-8"), c.value.getString(0, "UTF-8"), s, e));
            }
            return out;
        } finally {
            Lib.INSTANCE.ap_result_free(r);
        }
    }

    /**
     * Like {@link #parse} with {@link Component#normalized} set: abbreviations in the street, unit
     * and region are expanded ("N Main St" becomes "North Main Street", "CA" becomes "California").
     * {@code lang} (a code, or several separated by commas) and {@code country} (a code like "US"
     * or a name) may be null; the country then comes from a country component, else the language
     * is guessed from the words.
     */
    public List<Component> parseNormalized(String text, String lang, String country) {
        Pointer h;
        synchronized (this) {
            if (handle == null) throw new IllegalStateException("AddressParser is closed");
            h = handle;
        }
        byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
        Memory buf = new Memory(Math.max(1, utf8.length));
        buf.write(0, utf8, 0, utf8.length);
        Pointer r = Lib.INSTANCE.ap_parse(h, buf, utf8.length);
        Pointer nr = Lib.INSTANCE.ap_result_normalize(r, lang, country);
        try {
            int n = (int) Lib.INSTANCE.ap_result_len(r);
            if (n == 0) return Collections.emptyList();
            List<Component> out = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                ApComponent c = Lib.INSTANCE.ap_result_get(r, i);
                ApComponent nc = Lib.INSTANCE.ap_result_get(nr, i);
                int s = text.offsetByCodePoints(0, (int) c.start);
                int e = text.offsetByCodePoints(s, (int) (c.end - c.start));
                out.add(new Component(c.label.getString(0, "UTF-8"), c.value.getString(0, "UTF-8"), s, e,
                    nc.value.getString(0, "UTF-8")));
            }
            return out;
        } finally {
            Lib.INSTANCE.ap_result_free(nr);
            Lib.INSTANCE.ap_result_free(r);
        }
    }

    /**
     * Expand the abbreviations in one value, without a model: {@code label} is "street", "unit"
     * or "region" (any other label returns the value unchanged). {@code lang} is a code or several
     * separated by commas, {@code country} a code or name, {@code postcode} helps pick the country
     * of an ambiguous region code; each may be null.
     */
    public static String normalize(String label, String value, String lang, String country, String postcode) {
        byte[] utf8 = value.getBytes(StandardCharsets.UTF_8);
        Memory buf = new Memory(Math.max(1, utf8.length));
        buf.write(0, utf8, 0, utf8.length);
        Pointer s = Lib.INSTANCE.ap_normalize_value(label, buf, utf8.length, lang, country, postcode);
        try {
            return s.getString(0, "UTF-8");
        } finally {
            Lib.INSTANCE.ap_string_free(s);
        }
    }

    /**
     * Probability (0..1) that the text contains an address, or null if the model has no
     * address-score head. Words that are not part of an address are also left out of parse().
     */
    public Float addressScore(String text) {
        Pointer h;
        synchronized (this) {
            if (handle == null) throw new IllegalStateException("AddressParser is closed");
            h = handle;
        }
        byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
        Memory buf = new Memory(Math.max(1, utf8.length));
        buf.write(0, utf8, 0, utf8.length);
        float s = Lib.INSTANCE.ap_address_score(h, buf, utf8.length);
        return s < 0 ? null : s;
    }

    /**
     * Addresses and phone numbers found anywhere in a long text (a web page, an email), in
     * order. Address matches scoring below {@code minScore} are dropped (0.5 is a good default).
     */
    public List<Match> extract(String text, float minScore) {
        Pointer h;
        synchronized (this) {
            if (handle == null) throw new IllegalStateException("AddressParser is closed");
            h = handle;
        }
        byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
        Memory buf = new Memory(Math.max(1, utf8.length));
        buf.write(0, utf8, 0, utf8.length);
        Pointer ms = Lib.INSTANCE.ap_extract(h, buf, utf8.length, minScore);
        try {
            int n = (int) Lib.INSTANCE.ap_matches_len(ms);
            if (n == 0) return Collections.emptyList();
            // code point index -> UTF-16 index
            int[] cp = new int[text.codePointCount(0, text.length()) + 1];
            for (int i = 0, k = 0; i < text.length(); k++) {
                cp[k] = i;
                i += Character.charCount(text.codePointAt(i));
            }
            cp[cp.length - 1] = text.length();
            List<Match> out = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                ApMatch m = Lib.INSTANCE.ap_matches_get(ms, i);
                int k = (int) Lib.INSTANCE.ap_result_len(m.components);
                List<Component> comps = new ArrayList<>(k);
                for (int j = 0; j < k; j++) {
                    ApComponent c = Lib.INSTANCE.ap_result_get(m.components, j);
                    comps.add(new Component(c.label.getString(0, "UTF-8"), c.value.getString(0, "UTF-8"),
                        cp[(int) c.start], cp[(int) c.end]));
                }
                out.add(new Match(m.kind.getString(0, "UTF-8"), m.text.getString(0, "UTF-8"),
                    cp[(int) m.start], cp[(int) m.end], m.score < 0 ? null : m.score, comps));
            }
            return out;
        } finally {
            Lib.INSTANCE.ap_matches_free(ms);
        }
    }

    /** label to value, in input order; a repeated label's values are joined with a space. */
    public Map<String, String> parseMap(String text) {
        Map<String, String> m = new LinkedHashMap<>();
        for (Component c : parse(text)) m.merge(c.label, c.value, (a, b) -> a + " " + b);
        return m;
    }

    @Override
    public synchronized void close() {
        if (handle != null) {
            Lib.INSTANCE.ap_parser_free(handle);
            handle = null;
        }
    }
}
