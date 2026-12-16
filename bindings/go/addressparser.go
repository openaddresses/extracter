// Package addressparser splits a postal address into labelled components
// (name, house_number, street, unit, district, city, region, postcode, country).
//
// It wraps the Rust runtime's C interface through cgo, so the native library must
// be built first (cargo build --release --manifest-path rust/Cargo.toml) and be
// findable by the linker, e.g.
//
//	CGO_LDFLAGS="-L/path/to/rust/target/release" go build
//
//	p, err := addressparser.Open("model.bin")
//	if err != nil { ... }
//	defer p.Close()
//	for _, c := range p.Parse("10 Downing Street, London SW1A 2AA") {
//		fmt.Println(c.Label, c.Value)
//	}
//
// A Parser is safe for concurrent use.
package addressparser

/*
#cgo CFLAGS: -I${SRCDIR}/../c
#cgo LDFLAGS: -laddressparser
#include <stdlib.h>
#include "addressparser.h"
*/
import "C"

import (
	"errors"
	"runtime"
	"unsafe"
)

// Component is one labelled part of an address.
type Component struct {
	Label string // name, house_number, street, unit, district, city, region, postcode, country
	Value string // the input text it covers; equals input[StartByte:EndByte]
	// Start and End are offsets into the input in Unicode code points (runes).
	Start, End int
	// StartByte and EndByte are offsets into the input in bytes.
	StartByte, EndByte int
	// Normalized is the expanded form of a street, unit or region ("N Main St" becomes
	// "North Main Street"); filled by ParseNormalized, empty from Parse.
	Normalized string
}

// Parser holds a loaded model.
type Parser struct {
	p *C.ap_parser
}

func wrap(p *C.ap_parser, cerr *C.char) (*Parser, error) {
	if p == nil {
		msg := "failed to load model"
		if cerr != nil {
			msg = C.GoString(cerr)
			C.ap_string_free(cerr)
		}
		return nil, errors.New("addressparser: " + msg)
	}
	parser := &Parser{p: p}
	runtime.SetFinalizer(parser, (*Parser).Close)
	return parser, nil
}

// Open loads a model.bin from disk.
func Open(path string) (*Parser, error) {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	var cerr *C.char
	return wrap(C.ap_parser_open(cpath, &cerr), cerr)
}

// FromBytes loads a model from memory (the bytes are copied).
func FromBytes(model []byte) (*Parser, error) {
	if len(model) == 0 {
		return nil, errors.New("addressparser: empty model")
	}
	var cerr *C.char
	return wrap(C.ap_parser_from_bytes((*C.uint8_t)(unsafe.Pointer(&model[0])), C.size_t(len(model)), &cerr), cerr)
}

// Close releases the model. Calling Parse after Close panics.
func (p *Parser) Close() error {
	if p.p != nil {
		C.ap_parser_free(p.p)
		p.p = nil
		runtime.SetFinalizer(p, nil)
	}
	return nil
}

// Parse returns the components of an address in input order.
func (p *Parser) Parse(text string) []Component {
	if p.p == nil {
		panic("addressparser: Parse on closed Parser")
	}
	var ctext *C.char
	if len(text) > 0 {
		ctext = (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	}
	r := C.ap_parse(p.p, ctext, C.size_t(len(text)))
	runtime.KeepAlive(text)
	defer C.ap_result_free(r)
	n := int(C.ap_result_len(r))
	out := make([]Component, n)
	for i := 0; i < n; i++ {
		c := C.ap_result_get(r, C.size_t(i))
		out[i] = Component{
			Label: C.GoString(c.label), Value: C.GoString(c.value),
			Start: int(c.start), End: int(c.end), StartByte: int(c.start_byte), EndByte: int(c.end_byte),
		}
	}
	runtime.KeepAlive(p)
	return out
}

func optC(s string) *C.char {
	if s == "" {
		return nil
	}
	return C.CString(s)
}

func freeC(p *C.char) {
	if p != nil {
		C.free(unsafe.Pointer(p))
	}
}

// ParseNormalized is Parse with Normalized filled in: abbreviations in the street, unit and
// region are expanded ("N Main St" becomes "North Main Street", "CA" becomes "California").
// lang (a code, or several separated by commas) and country (a code like "US" or a name)
// may be empty; the country then comes from a country component, else the language is
// guessed from the words.
func (p *Parser) ParseNormalized(text, lang, country string) []Component {
	if p.p == nil {
		panic("addressparser: ParseNormalized on closed Parser")
	}
	var ctext *C.char
	if len(text) > 0 {
		ctext = (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	}
	r := C.ap_parse(p.p, ctext, C.size_t(len(text)))
	runtime.KeepAlive(text)
	defer C.ap_result_free(r)
	clang, ccountry := optC(lang), optC(country)
	defer freeC(clang)
	defer freeC(ccountry)
	nr := C.ap_result_normalize(r, clang, ccountry)
	defer C.ap_result_free(nr)
	n := int(C.ap_result_len(r))
	out := make([]Component, n)
	for i := 0; i < n; i++ {
		c := C.ap_result_get(r, C.size_t(i))
		out[i] = Component{
			Label: C.GoString(c.label), Value: C.GoString(c.value),
			Start: int(c.start), End: int(c.end), StartByte: int(c.start_byte), EndByte: int(c.end_byte),
			Normalized: C.GoString(C.ap_result_get(nr, C.size_t(i)).value),
		}
	}
	runtime.KeepAlive(p)
	return out
}

// Normalize expands the abbreviations in one value without a model: label is "street", "unit"
// or "region" (any other label returns value unchanged). lang is a code or several separated
// by commas, country a code or name, postcode helps pick the country of an ambiguous region
// code; each may be empty.
func Normalize(label, value, lang, country, postcode string) string {
	clabel := C.CString(label)
	defer C.free(unsafe.Pointer(clabel))
	var cvalue *C.char
	if len(value) > 0 {
		cvalue = (*C.char)(unsafe.Pointer(unsafe.StringData(value)))
	}
	clang, ccountry, cpost := optC(lang), optC(country), optC(postcode)
	defer freeC(clang)
	defer freeC(ccountry)
	defer freeC(cpost)
	s := C.ap_normalize_value(clabel, cvalue, C.size_t(len(value)), clang, ccountry, cpost)
	runtime.KeepAlive(value)
	defer C.ap_string_free(s)
	return C.GoString(s)
}

// Match is an address or phone number found by Extract.
type Match struct {
	Kind       string // "address" or "phone"
	Text       string
	Start, End int // offsets in Unicode code points
	StartByte  int // offsets in bytes: text[StartByte:EndByte] == Text
	EndByte    int
	Score      float32 // address score; -1 for phone matches
	Components []Component
}

// Extract finds addresses and phone numbers anywhere in a long text (a web page, an
// email), in order. Address matches scoring below minScore are dropped (0.5 is a good
// default). Component offsets point into the whole text.
func (p *Parser) Extract(text string, minScore float32) []Match {
	if p.p == nil {
		panic("addressparser: Extract on closed Parser")
	}
	var ctext *C.char
	if len(text) > 0 {
		ctext = (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	}
	ms := C.ap_extract(p.p, ctext, C.size_t(len(text)), C.float(minScore))
	runtime.KeepAlive(text)
	defer C.ap_matches_free(ms)
	n := int(C.ap_matches_len(ms))
	out := make([]Match, n)
	for i := 0; i < n; i++ {
		m := C.ap_matches_get(ms, C.size_t(i))
		k := int(C.ap_result_len(m.components))
		comps := make([]Component, k)
		for j := 0; j < k; j++ {
			c := C.ap_result_get(m.components, C.size_t(j))
			comps[j] = Component{
				Label: C.GoString(c.label), Value: C.GoString(c.value),
				Start: int(c.start), End: int(c.end), StartByte: int(c.start_byte), EndByte: int(c.end_byte),
			}
		}
		out[i] = Match{
			Kind: C.GoString(m.kind), Text: C.GoString(m.text),
			Start: int(m.start), End: int(m.end), StartByte: int(m.start_byte), EndByte: int(m.end_byte),
			Score: float32(m.score), Components: comps,
		}
	}
	runtime.KeepAlive(p)
	return out
}

// AddressScore returns the probability (0..1) that text contains an address. ok is false
// for models without an address-score head. Words that are not part of an address are
// also left out of Parse results.
func (p *Parser) AddressScore(text string) (score float32, ok bool) {
	if p.p == nil {
		panic("addressparser: AddressScore on closed Parser")
	}
	var ctext *C.char
	if len(text) > 0 {
		ctext = (*C.char)(unsafe.Pointer(unsafe.StringData(text)))
	}
	s := float32(C.ap_address_score(p.p, ctext, C.size_t(len(text))))
	runtime.KeepAlive(text)
	runtime.KeepAlive(p)
	return s, s >= 0
}

// ParseMap returns label -> value. A repeated label's values are joined with a space.
func (p *Parser) ParseMap(text string) map[string]string {
	m := map[string]string{}
	for _, c := range p.Parse(text) {
		if v, ok := m[c.Label]; ok {
			m[c.Label] = v + " " + c.Value
		} else {
			m[c.Label] = c.Value
		}
	}
	return m
}

// Version reports the native library version.
func Version() string { return C.GoString(C.ap_version()) }
