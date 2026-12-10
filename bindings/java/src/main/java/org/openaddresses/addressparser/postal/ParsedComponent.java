package org.openaddresses.addressparser.postal;

/** Same shape as jpostal's {@code com.mapzen.jpostal.ParsedComponent}. */
public class ParsedComponent {
    private final String value;
    private final String label;

    public ParsedComponent(String value, String label) {
        this.value = value;
        this.label = label;
    }

    public String getValue() {
        return value;
    }

    public String getLabel() {
        return label;
    }

    @Override
    public String toString() {
        return label + ": " + value;
    }
}
