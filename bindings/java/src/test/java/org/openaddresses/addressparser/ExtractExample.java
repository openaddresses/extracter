package org.openaddresses.addressparser;

import java.nio.file.Files;
import java.nio.file.Path;

/** Prints the addresses and phone numbers in a text file: ExtractExample model.bin page.txt */
public class ExtractExample {
    public static void main(String[] args) throws Exception {
        String text = Files.readString(Path.of(args[1]));
        try (AddressParser p = AddressParser.open(args[0])) {
            for (Match m : p.extract(text, 0.5f)) {
                if (!text.substring(m.start, m.end).equals(m.text)) throw new AssertionError("offsets");
                System.out.println(m);
            }
        }
    }
}
