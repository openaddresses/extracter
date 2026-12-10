//! Python bindings: `addressparser_native.Parser`.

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

    /// Like parse() but returns (label, start, end) char offsets into the input.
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
}

#[pymodule]
fn addressparser_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyParser>()?;
    Ok(())
}
