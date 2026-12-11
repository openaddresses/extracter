//! libpostal compatibility: its labels, its value formatting, and where to find the model.
//!
//! libpostal's parser returns (value, label) pairs whose values are lowercased with
//! whitespace collapsed, and labels from its own set (house, road, suburb, state, ...).
//! `to_libpostal` converts our components to that shape so code written against
//! libpostal can switch with an import change.

use std::path::PathBuf;

use crate::Component;

/// Our label -> libpostal's label.
pub fn libpostal_label(label: &str) -> &'static str {
    match label {
        "name" => "house",
        "house_number" => "house_number",
        "street" => "road",
        "unit" => "unit",
        "district" => "suburb",
        "city" => "city",
        "region" => "state",
        "postcode" => "postcode",
        "country" => "country",
        _ => "house",
    }
}

/// libpostal-style value: lowercase, whitespace runs collapsed to one space.
pub fn libpostal_value(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

/// Components as libpostal (value, label) pairs, in input order. Labels libpostal doesn't
/// have (phone) are left out, so code written for libpostal never sees an unexpected label.
pub fn to_libpostal(comps: &[Component]) -> Vec<(String, &'static str)> {
    comps
        .iter()
        .filter(|c| c.label != "phone")
        .map(|c| (libpostal_value(&c.value), libpostal_label(c.label)))
        .collect()
}

/// Where the compatibility layers look for the model when not given a path:
/// $ADDRESSPARSER_MODEL, else model.bin in $ADDRESSPARSER_DATA_DIR, else in
/// $XDG_DATA_HOME/addressparser (default ~/.local/share/addressparser), or on Windows
/// %LOCALAPPDATA%\addressparser.
pub fn default_model_path() -> PathBuf {
    if let Some(p) = std::env::var_os("ADDRESSPARSER_MODEL") {
        return PathBuf::from(p);
    }
    default_data_dir().join("model.bin")
}

pub fn default_data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("ADDRESSPARSER_DATA_DIR") {
        return PathBuf::from(d);
    }
    if cfg!(windows) {
        if let Some(d) = std::env::var_os("LOCALAPPDATA") {
            return PathBuf::from(d).join("addressparser");
        }
    }
    if let Some(d) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(d).join("addressparser");
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_default();
    PathBuf::from(home).join(".local").join("share").join("addressparser")
}

/// Message for a missing model, with the download command.
pub fn missing_model_message(path: &std::path::Path, err: &str) -> String {
    format!(
        "addressparser: could not load the model from {} ({err}). Download it with\n  \
         mkdir -p {dir} && curl -L -o {path} https://openaddresses.github.io/extracter/model.bin\n\
         or set ADDRESSPARSER_MODEL to its path.",
        path.display(),
        dir = path.parent().map(|p| p.display().to_string()).unwrap_or_else(|| ".".into()),
        path = path.display(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn libpostal_output_leaves_out_phone() {
        let c = |label, value: &str| Component {
            label, value: value.into(), start: 0, end: 0, start_byte: 0, end_byte: 0,
        };
        let out = to_libpostal(&[c("street", "Main  St"), c("phone", "555-0100"), c("city", "Springfield")]);
        assert_eq!(out, vec![("main st".to_string(), "road"), ("springfield".to_string(), "city")]);
    }

    #[test]
    fn values_and_labels_match_libpostal_style() {
        assert_eq!(libpostal_value("Pennsylvania  Ave. NW"), "pennsylvania ave. nw");
        assert_eq!(libpostal_value("Straße\n5"), "straße 5");
        assert_eq!(libpostal_label("street"), "road");
        assert_eq!(libpostal_label("region"), "state");
    }
}
