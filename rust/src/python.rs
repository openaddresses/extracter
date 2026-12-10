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

    /// Like parse() but returns (label, start, end) str offsets into the input.
    fn parse_spans(&self, text: &str) -> Vec<(&'static str, usize, usize)> {
        let mut s = self.scratch.borrow_mut();
        self.inner.parse_with(text, &mut s).into_iter().map(|c| (c.label, c.start, c.end)).collect()
    }

    /// Hashed feature ids per token (for parity checks against the Python reference).
    fn features(&self, text: &str) -> Vec<Vec<u32>> {
        self.inner.debug_features(text)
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

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyParser>()?;
    m.add_function(wrap_pyfunction!(_to_libpostal, m)?)?;
    m.add_function(wrap_pyfunction!(default_model_path, m)?)?;
    m.add_function(wrap_pyfunction!(_missing_model_message, m)?)?;
    Ok(())
}
