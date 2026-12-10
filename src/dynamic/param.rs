//! Params whose type is decided by the node that reads them.

use pondrs::{Dataset, Never, PondError};
use serde::de::DeserializeOwned;
use serde::{Serialize, Serializer};

use super::error::DynError;
use super::value::DynValue;

/// A param holding a YAML value.
///
/// Loads as the [`serde_yaml::Value`]; a [`Decoder`] turns it into a node
/// argument's type when the node is built. Its
/// [`content_hash`](Dataset::content_hash) is [`pondrs::datasets::param_hash`]
/// of the value, equal to `Param<T>`'s for the same data, so `CacheHook` keys
/// match a typed pipeline's.
#[derive(Debug, Clone)]
pub struct DynParam(pub serde_yaml::Value);

impl Serialize for DynParam {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // As `Param<T>` (a newtype struct) serializes: the value itself.
        self.0.serialize(serializer)
    }
}

impl Dataset for DynParam {
    type LoadItem = serde_yaml::Value;
    type SaveItem = Never;
    type Error = PondError;

    fn load(&self) -> Result<serde_yaml::Value, PondError> {
        Ok(self.0.clone())
    }

    fn save(&self, output: Never) -> Result<(), PondError> {
        match output {}
    }

    fn is_param(&self) -> bool {
        true
    }

    fn is_persistent(&self) -> bool {
        true
    }

    fn content_hash(&self) -> Option<u64> {
        pondrs::datasets::param_hash(&self.0)
    }

    /// Ends in `Param`, so pondrs' checks treat it as a param, as they do `Param<T>`.
    fn type_string(&self) -> &'static str {
        "pondrs_py::dynamic::Param"
    }

    fn html(&self) -> Option<String> {
        let yaml = serde_yaml::to_string(&self.0).ok()?;
        let escaped = yaml.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        Some(format!(
            "<pre style=\"font-family:monospace;font-size:13px;background:#f5f5f5;\
             border:1px solid #ccc;padding:8px;overflow:auto\">{escaped}</pre>"
        ))
    }
}

/// Decodes a param's YAML value into a node argument's type.
pub type Decoder = fn(&serde_yaml::Value) -> Result<DynValue, DynError>;

fn decode<T: DeserializeOwned + 'static>(value: &serde_yaml::Value) -> Result<DynValue, DynError> {
    serde_yaml::from_value::<T>(value.clone())
        .map(DynValue::new)
        .map_err(|e| DynError::Config(format!("cannot decode into `{}`: {e}", std::any::type_name::<T>())))
}

/// The [`Decoder`] for `T`.
pub fn decoder<T: DeserializeOwned + 'static>() -> Decoder {
    decode::<T>
}
