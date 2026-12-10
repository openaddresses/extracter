package org.openaddresses.addressparser.postal;

import com.sun.jna.Library;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import com.sun.jna.Structure;

/**
 * Drop-in for jpostal's {@code com.mapzen.jpostal.AddressParser}:
 *
 * <pre>{@code
 * // before: import com.mapzen.jpostal.AddressParser;
 * import org.openaddresses.addressparser.postal.AddressParser;
 * import org.openaddresses.addressparser.postal.ParsedComponent;
 *
 * AddressParser p = AddressParser.getInstance();
 * for (ParsedComponent c : p.parseAddress("781 Franklin Ave Crown Heights Brooklyn NY 11216"))
 *     System.out.println(c.getLabel() + ": " + c.getValue());
 * }</pre>
 *
 * Values are lowercased with whitespace collapsed and labels use libpostal's names, as
 * libpostal returns them. The model is loaded from $ADDRESSPARSER_MODEL or
 * ~/.local/share/addressparser/model.bin; {@link #getInstanceDataDir} takes a directory.
 */
public final class AddressParser {

    interface Lib extends Library {
        Lib INSTANCE = Native.load("addressparser", Lib.class);

        boolean libpostal_setup();
        boolean libpostal_setup_parser();
        boolean libpostal_setup_parser_datadir(String datadir);
        void libpostal_teardown_parser();
        Options.ByValue libpostal_get_address_parser_default_options();
        Response libpostal_parse_address(String address, Options.ByValue options);
        void libpostal_address_parser_response_destroy(Response r);
    }

    @Structure.FieldOrder({"language", "country"})
    public static class Options extends Structure {
        public Pointer language, country;

        public static class ByValue extends Options implements Structure.ByValue {}
    }

    @Structure.FieldOrder({"num_components", "components", "labels"})
    public static class Response extends Structure {
        public long num_components;  // size_t
        public Pointer components, labels;
    }

    private static AddressParser instance;

    private AddressParser(String dataDir) {
        boolean ok = Lib.INSTANCE.libpostal_setup()
            && (dataDir == null ? Lib.INSTANCE.libpostal_setup_parser() : Lib.INSTANCE.libpostal_setup_parser_datadir(dataDir));
        if (!ok) throw new RuntimeException("Error loading addressparser model (see stderr for the download command)");
    }

    /** The shared parser, loading the model from the default location on first use. */
    public static synchronized AddressParser getInstance() {
        if (instance == null) instance = new AddressParser(null);
        return instance;
    }

    /** The shared parser, loading dataDir/model.bin on first use. */
    public static synchronized AddressParser getInstanceDataDir(String dataDir) {
        if (instance == null) instance = new AddressParser(dataDir);
        return instance;
    }

    public ParsedComponent[] parseAddress(String address) {
        return parseAddressWithOptions(address, new ParserOptions.Builder().build());
    }

    /** Options are accepted for compatibility and ignored: the model is multilingual. */
    public ParsedComponent[] parseAddressWithOptions(String address, ParserOptions options) {
        Response r = Lib.INSTANCE.libpostal_parse_address(address, Lib.INSTANCE.libpostal_get_address_parser_default_options());
        if (r == null) return new ParsedComponent[0];
        try {
            int n = (int) r.num_components;
            if (n == 0) return new ParsedComponent[0];
            Pointer[] values = r.components.getPointerArray(0, n);
            Pointer[] labels = r.labels.getPointerArray(0, n);
            ParsedComponent[] out = new ParsedComponent[n];
            for (int i = 0; i < n; i++)
                out[i] = new ParsedComponent(values[i].getString(0, "UTF-8"), labels[i].getString(0, "UTF-8"));
            return out;
        } finally {
            Lib.INSTANCE.libpostal_address_parser_response_destroy(r);
        }
    }
}
