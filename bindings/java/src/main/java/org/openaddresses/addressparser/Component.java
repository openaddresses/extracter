package org.openaddresses.addressparser;

/** One labelled part of an address. */
public final class Component {
    /** name, house_number, street, unit, district, city, region, postcode or country */
    public final String label;
    /** The input text this component covers: {@code input.substring(start, end)}. */
    public final String value;
    /** Offsets into the input as Java {@code String} (UTF-16) indices. */
    public final int start, end;
    /**
     * The expanded form of a street, unit or region ("N Main St" becomes "North Main Street");
     * set by {@link AddressParser#parseNormalized}, otherwise null.
     */
    public final String normalized;

    Component(String label, String value, int start, int end) {
        this(label, value, start, end, null);
    }

    Component(String label, String value, int start, int end, String normalized) {
        this.label = label;
        this.value = value;
        this.start = start;
        this.end = end;
        this.normalized = normalized;
    }

    @Override
    public String toString() {
        return label + "=" + value;
    }
}
