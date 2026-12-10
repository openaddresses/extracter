package parser

import (
	"os"
	"testing"
)

func TestParseAddress(t *testing.T) {
	if os.Getenv("ADDRESSPARSER_MODEL") == "" {
		t.Skip("ADDRESSPARSER_MODEL not set")
	}
	got := ParseAddress("Flat 3, 221B Baker St., London NW1 6XE")
	want := []ParsedComponent{{"unit", "flat 3"}, {"house_number", "221b"}, {"road", "baker st."}, {"city", "london"}, {"postcode", "nw1 6xe"}}
	if len(got) != len(want) {
		t.Fatalf("got %v", got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("%d: got %v want %v", i, got[i], want[i])
		}
	}
}
