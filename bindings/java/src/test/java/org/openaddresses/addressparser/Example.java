package org.openaddresses.addressparser;

/** java -Djna.library.path=... Example MODEL.bin "address" ... */
public class Example {
    public static void main(String[] args) {
        try (AddressParser parser = AddressParser.open(args[0])) {
            for (int i = 1; i < args.length; i++) {
                System.out.println(args[i]);
                for (Component c : parser.parse(args[i]))
                    System.out.println("  " + c.label + " = " + c.value + "  [" + c.start + ", " + c.end + ")"
                        + (args[i].substring(c.start, c.end).equals(c.value) ? "" : "  OFFSET MISMATCH"));
                System.out.println("  " + parser.parseMap(args[i]));
                for (Component c : parser.parseNormalized(args[i], null, null))
                    if (!c.normalized.equals(c.value)) System.out.println("  " + c.value + " -> " + c.normalized);
            }
        }
    }
}
