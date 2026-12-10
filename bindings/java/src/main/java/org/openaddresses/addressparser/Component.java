package org.openaddresses.addressparser;

/** One labelled part of an address. */
public final class Component {
    /** name, house_number, street, unit, district, city, region, postcode or country */
    public final String label;
    /** The input text this component covers: {@code input.substring(start, end)}. */
    public final String value;
    /** Offsets into the input as Java {@code String} (UTF-16) indices. */
    public final int start, end;

    Component(String label, String value, int start, int end) {
        this.label = label;
        this.value = value;
        this.start = start;
        this.end = end;
    }

    @Override
    public String toString() {
        return label + "=" + value;
    }
}
