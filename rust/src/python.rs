//! Python bindings: `addressparser_native.Parser`.
//!
//!     from addressparser_native import Parser
//!     p = Parser("model.bin")
//!     p.parse("10 Downing Street, London SW1A 2AA")       # [("house_number", "10"), ...]
//!     p.parse_dict("10 Downing Street, London SW1A 2AA")  # {"house_number": "10", ...}
//!     p.components("...")  # [{"label", "value", "start", "end"}]; text[start:end] == value

use std::cell::RefCell;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{Parser as CoreParser, Scratch};

#[pyclass(name = "Parser", unsendable)]
struct PyParser {
    inner: CoreParser,
    scratch: RefCell<Scratch>,
}

#[pymethods]
impl PyParser {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let inner = CoreParser::from_file(path).map_err(PyValueError::new_err)?;
        Ok(PyParser { inner, scratch: RefCell::new(Scratch::default()) })
    }

    /// Parse one address into a list of (label, value) pairs in input order.
    fn parse(&self, text: &str) -> Vec<(&'static str, String)> {
        let mut s = self.scratch.borrow_mut();
        self.inner.parse_with(text, &mut s).into_iter().map(|c| (c.label, c.value)).collect()
    }

    /// Parse many addresses; releases the GIL while working.
    fn parse_many(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<(&'static str, String)>> {
        let inner = &self.inner;
        py.detach(|| {
            let mut s = Scratch::default();
            texts
                .iter()
                .map(|t| inner.parse_with(t, &mut s).into_iter().map(|c| (c.label, c.value)).collect())
                .collect()
        })
    }

    /// {label: value}; a repeated label's values are joined with a space.
    fn parse_dict<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let mut s = self.scratch.borrow_mut();
        let d = pyo3::types::PyDict::new(py);  // keeps input order
        for c in self.inner.parse_with(text, &mut s) {
            match d.get_item(c.label)? {
                Some(v) => d.set_item(c.label, format!("{} {}", v.extract::<String>()?, c.value))?,
                None => d.set_item(c.label, c.value)?,
            }
        }
        Ok(d)
    }

    /// Components as dicts with label, value, start and end (str indices: text[start:end] == value).
    fn components<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
        let mut s = self.scratch.borrow_mut();
        self.inner
            .parse_with(text, &mut s)
            .into_iter()
            .map(|c| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("label", c.label)?;
                d.set_item("value", c.value)?;
                d.set_item("start", c.start)?;
                d.set_item("end", c.end)?;
                Ok(d)
            })
            .collect()
    }

    /// Addresses and phone numbers found anywhere in a long text, in order. Each is a dict:
    /// kind ("address" or "phone"), text, start, end (str indices), score (address score,
    /// None for phones) and components (dicts with label, value, start, end into the text).
    /// Address matches scoring below min_score are dropped.
    /// Addresses and phone numbers anywhere in a long text. finder=False runs the full tagger
    /// over the whole text; finder_threshold overrides the finder's default threshold.
    #[pyo3(signature = (text, min_score=0.5, finder=true, finder_threshold=None, finder_context=None))]
    fn extract<'py>(&self, py: Python<'py>, text: &str, min_score: f32, finder: bool, finder_threshold: Option<f32>,
                    finder_context: Option<usize>) -> PyResult<Vec<Bound<'py, pyo3::types::PyDict>>> {
        let inner = &self.inner;
        let th = finder.then(|| (finder_threshold.unwrap_or(crate::extract::FIND_THRESHOLD),
                                 finder_context.unwrap_or(crate::extract::CONTEXT)));
        let matches = py.detach(|| inner.extract_with(text, min_score, th));
        matches
            .into_iter()
            .map(|m| {
                let d = pyo3::types::PyDict::new(py);
                d.set_item("kind", m.kind)?;
                d.set_item("text", m.text)?;
                d.set_item("start", m.start)?;
                d.set_item("end", m.end)?;
                d.set_item("score", m.score)?;
                let comps: PyResult<Vec<_>> = m
                    .components
                    .into_iter()
                    .map(|c| {
                        let cd = pyo3::types::PyDict::new(py);
                        cd.set_item("label", c.label)?;
                        cd.set_item("value", c.value)?;
                        cd.set_item("start", c.start)?;
                        cd.set_item("end", c.end)?;
                        Ok(cd)
                    })
                    .collect();
                d.set_item("components", comps?)?;
                Ok(d)
            })
            .collect()
    }

    /// Like parse() but returns (label, start, end) str offsets into the input.
    fn parse_spans(&self, text: &str) -> Vec<(&'static str, usize, usize)> {
        let mut s = self.scratch.borrow_mut();
        self.inner.parse_with(text, &mut s).into_iter().map(|c| (c.label, c.start, c.end)).collect()
    }

    /// Hashed feature ids per token (for parity checks against the Python reference).
    fn features(&self, text: &str) -> Vec<Vec<u32>> {
        self.inner.debug_features(text)
    }

    /// (start, end, feature ids) per token of a long text, as extract() tokenizes it.
    fn long_text_features(&self, py: Python<'_>, text: &str) -> Vec<(usize, usize, Vec<u32>)> {
        let inner = &self.inner;
        py.detach(|| inner.long_text_features(text))
    }

    /// (start, end, probability) per token from the stage-1 finder; empty without one.
    fn finder_probs(&self, text: &str) -> Vec<(usize, usize, f32)> {
        self.inner.finder_probs(text)
    }

    #[getter]
    fn has_finder(&self) -> bool {
        self.inner.has_finder()
    }

    fn logits(&self, text: &str) -> Vec<f32> {
        self.inner.debug_logits(text)
    }

    fn labels(&self) -> Vec<&'static str> {
        self.inner.labels().to_vec()
    }

    /// Probability (0..1) that the text contains an address; None if the model has no score head.
    fn address_score(&self, text: &str) -> Option<f32> {
        self.inner.address_score(text)
    }

    #[getter]
    fn has_score(&self) -> bool {
        self.inner.has_score()
    }
}

/// libpostal-style (value, label) pairs: lowercased values, libpostal label names.
#[pyfunction]
fn _to_libpostal(parser: &PyParser, text: &str) -> Vec<(String, &'static str)> {
    let mut s = parser.scratch.borrow_mut();
    crate::compat::to_libpostal(&parser.inner.parse_with(text, &mut s))
}

/// Default model path (ADDRESSPARSER_MODEL, ADDRESSPARSER_DATA_DIR, XDG data dir).
#[pyfunction]
fn default_model_path() -> String {
    crate::compat::default_model_path().to_string_lossy().into_owned()
}

#[pyfunction]
fn _missing_model_message(path: &str, err: &str) -> String {
    crate::compat::missing_model_message(std::path::Path::new(path), err)
}

/// Expand abbreviations in parsed street, unit and region values: `components` is [(label, value)];
/// returns [(label, value, normalized)]. `lang` (a code or a list of codes) or `country` (ISO
/// code or name) picks the dictionaries and region names; a country component is used if neither is
/// given, else the language is guessed from the words and region codes must be unambiguous.
#[pyfunction]
#[pyo3(signature = (components, lang=None, country=None))]
fn normalize(components: Vec<(String, String)>, lang: Option<Bound<'_, PyAny>>, country: Option<&str>)
    -> PyResult<Vec<(String, String, String)>> {
    let langs: Option<Vec<String>> = match lang {
        None => None,
        Some(l) => Some(match l.extract::<String>() {
            Ok(one) => vec![one],
            Err(_) => l.extract::<Vec<String>>()?,
        }),
    };
    let refs: Vec<(&str, &str)> = components.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let out = crate::normalize::normalize(&refs, langs.as_deref(), country);
    Ok(components.into_iter().zip(out).map(|((l, v), n)| (l, v, n)).collect())
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyParser>()?;
    m.add_function(wrap_pyfunction!(_to_libpostal, m)?)?;
    m.add_function(wrap_pyfunction!(default_model_path, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(_missing_model_message, m)?)?;
    Ok(())
}
