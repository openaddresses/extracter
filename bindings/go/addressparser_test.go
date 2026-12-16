package addressparser

import (
	"os"
	"strings"
	"sync"
	"testing"
)

// Set AP_MODEL to a model.bin to run these tests.
func open(t *testing.T) *Parser {
	path := os.Getenv("AP_MODEL")
	if path == "" {
		t.Skip("AP_MODEL not set")
	}
	p, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestParse(t *testing.T) {
	p := open(t)
	defer p.Close()
	text := "1600 Pennsylvania Ave NW, Washington, DC 20500"
	got := p.ParseMap(text)
	want := map[string]string{"house_number": "1600", "street": "Pennsylvania Ave NW", "city": "Washington", "region": "DC", "postcode": "20500"}
	for k, v := range want {
		if got[k] != v {
			t.Errorf("%s: got %q want %q (all: %v)", k, got[k], v, got)
		}
	}
	for _, c := range p.Parse("Straße 5\n10115 Berlin") {
		if "Straße 5\n10115 Berlin"[c.StartByte:c.EndByte] != c.Value {
			t.Errorf("byte offsets wrong for %+v", c)
		}
	}
}

func TestConcurrent(t *testing.T) {
	p := open(t)
	defer p.Close()
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				if len(p.Parse("10 Downing Street, London SW1A 2AA")) != 4 {
					t.Error("unexpected parse")
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestOpenError(t *testing.T) {
	if _, err := Open("/does/not/exist.bin"); err == nil {
		t.Fatal("expected error")
	}
}

func BenchmarkParse(b *testing.B) {
	path := os.Getenv("AP_MODEL")
	if path == "" {
		b.Skip("AP_MODEL not set")
	}
	p, _ := Open(path)
	defer p.Close()
	for i := 0; i < b.N; i++ {
		p.Parse("350 5th Ave Suite 3400 New York NY 10118")
	}
}

func TestAddressScore(t *testing.T) {
	p := open(t)
	defer p.Close()
	s, ok := p.AddressScore("1600 Pennsylvania Ave NW, Washington, DC 20500")
	if !ok {
		t.Skip("model has no address score")
	}
	if n, _ := p.AddressScore("hello, how are you doing today?"); s < 0.5 || n > 0.5 {
		t.Errorf("address %.3f, not an address %.3f", s, n)
	}
}

func TestExtract(t *testing.T) {
	p := open(t)
	defer p.Close()
	page := strings.Repeat("Welcome! Large pizza $14.99. Visit us:\nJoe's Pizza\n221 Main St\nBoston, MA 02110\nPhone: (617) 555-0134\nOpen daily 11am-10pm. ", 3)
	ms := p.Extract(page, 0.5)
	addrs := 0
	for _, m := range ms {
		if page[m.StartByte:m.EndByte] != m.Text {
			t.Errorf("offsets: %q vs %q", page[m.StartByte:m.EndByte], m.Text)
		}
		if m.Kind == "address" {
			addrs++
		}
	}
	if addrs != 3 {
		t.Errorf("found %d addresses: %+v", addrs, ms)
	}
}

func TestNormalize(t *testing.T) {
	for _, c := range []struct{ label, value, lang, country, postcode, want string }{
		{"street", "N Main St.", "", "", "", "North Main Street"},
		{"street", "Hauptstr.", "", "DE", "", "Hauptstraße"},
		{"street", "Av. Mayor", "es", "", "", "Avenida Mayor"},
		{"unit", "Apt 4B", "", "", "", "Apartment 4B"},
		{"region", "CA", "", "US", "", "California"},
		{"region", "CA", "", "", "94103", "California"},
		{"region", "CA", "", "", "", "CA"},
		{"city", "St. Louis", "", "", "", "St. Louis"},
	} {
		if got := Normalize(c.label, c.value, c.lang, c.country, c.postcode); got != c.want {
			t.Errorf("Normalize(%q, %q): got %q want %q", c.label, c.value, got, c.want)
		}
	}
}

func TestParseNormalized(t *testing.T) {
	p := open(t)
	defer p.Close()
	got := map[string]string{}
	for _, c := range p.ParseNormalized("221B N Baker St. Apt 4B, Sacramento, CA 95814", "", "US") {
		got[c.Label] = c.Normalized
	}
	if got["street"] != "North Baker Street" || got["unit"] != "Apartment 4B" || got["region"] != "California" {
		t.Errorf("unexpected: %v", got)
	}
}
