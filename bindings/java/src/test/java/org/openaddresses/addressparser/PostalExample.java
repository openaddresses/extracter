package org.openaddresses.addressparser;

import org.openaddresses.addressparser.postal.AddressParser;
import org.openaddresses.addressparser.postal.ParsedComponent;

/** jpostal-style usage; set ADDRESSPARSER_MODEL. */
public class PostalExample {
    public static void main(String[] args) {
        AddressParser p = AddressParser.getInstance();
        for (String a : args)
            for (ParsedComponent c : p.parseAddress(a))
                System.out.println(c.getLabel() + ": " + c.getValue());
    }
}
