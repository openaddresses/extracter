// Package parser is a drop-in for gopostal's parser package
// (github.com/openvenues/gopostal/parser):
//
//	// before: import "github.com/openvenues/gopostal/parser"
//	import "github.com/openaddresses/extracter/bindings/go/postal/parser"
//
//	parser.ParseAddress("781 Franklin Ave Crown Heights Brooklyn NY 11216")
//	// [{house_number 781} {road franklin ave} ...]
//
// Values are lowercased with whitespace collapsed and labels use libpostal's names, as
// libpostal returns them. The model loads on first use from $ADDRESSPARSER_MODEL or
// ~/.local/share/addressparser/model.bin (like gopostal, a missing model is fatal).
// Options are accepted and ignored: the model is multilingual.
package parser

/*
#cgo CFLAGS: -I${SRCDIR}/../../../c
#cgo LDFLAGS: -laddressparser
#include <stdlib.h>
#include <libpostal/libpostal.h>
*/
import "C"

import (
	"log"
	"sync"
	"unsafe"
)

// ParserOptions matches gopostal; both fields are ignored.
type ParserOptions struct {
	Language string
	Country  string
}

// ParsedComponent matches gopostal's.
type ParsedComponent struct {
	Label string `json:"label"`
	Value string `json:"value"`
}

var setup sync.Once

func ensureSetup() {
	setup.Do(func() {
		if !bool(C.libpostal_setup()) || !bool(C.libpostal_setup_parser()) {
			log.Fatal("Could not load the addressparser model (see the message above)")
		}
	})
}

func getDefaultParserOptions() ParserOptions {
	return ParserOptions{}
}

// ParseAddressOptions parses an address; options are ignored.
func ParseAddressOptions(address string, options ParserOptions) []ParsedComponent {
	ensureSetup()
	caddr := C.CString(address)
	defer C.free(unsafe.Pointer(caddr))
	r := C.libpostal_parse_address(caddr, C.libpostal_get_address_parser_default_options())
	if r == nil {
		return nil
	}
	defer C.libpostal_address_parser_response_destroy(r)
	n := int(r.num_components)
	values := unsafe.Slice(r.components, n)
	labels := unsafe.Slice(r.labels, n)
	out := make([]ParsedComponent, n)
	for i := 0; i < n; i++ {
		out[i] = ParsedComponent{Label: C.GoString(labels[i]), Value: C.GoString(values[i])}
	}
	return out
}

// ParseAddress parses an address into libpostal-style components.
func ParseAddress(address string) []ParsedComponent {
	return ParseAddressOptions(address, getDefaultParserOptions())
}
