//! Type-erased datasets.

use std::any::Any;

use pondrs::{Dataset, DatasetMeta, DatasetRef, Never};

use super::error::DynError;
use super::value::{DynValue, TypeInfo};

/// A dataset whose item types are only known at runtime.
///
/// [`meta`](Self::meta) is the *inner* dataset: its address is the dataset's
/// id, and its `type_string` and `yaml` are what a typed pipeline over the
/// same dataset reports, so names, viz and cache keys match.
pub trait ErasedDataset: Send + Sync {
    fn meta(&self) -> &dyn DatasetMeta;
    fn load_any(&self) -> Result<DynValue, DynError>;
    /// Save `value`; a value of the wrong type is an error naming both types.
    fn save_any(&self, value: DynValue) -> Result<(), DynError>;
    /// `None`: the dataset cannot be loaded (its `LoadItem` is [`Never`]).
    fn load_type(&self) -> Option<TypeInfo>;
    /// `None`: the dataset cannot be saved (its `SaveItem` is [`Never`]).
    fn save_type(&self) -> Option<TypeInfo>;
    /// The inner dataset, for downcasting to its concrete type.
    fn as_any(&self) -> &dyn Any;

    /// The dataset's id: the address of the inner dataset.
    fn id(&self) -> usize {
        pondrs::dataset_id(self.meta())
    }

    /// The reference nodes report for this dataset.
    fn dataset_ref(&self) -> DatasetRef<'_> {
        DatasetRef { id: self.id(), meta: self.meta(), name: None }
    }
}

/// `Some(T)`, or `None` for [`Never`].
pub fn item_type<T: 'static>() -> Option<TypeInfo> {
    let t = TypeInfo::of::<T>();
    if t.is::<Never>() { None } else { Some(t) }
}

/// A typed pondrs dataset behind [`ErasedDataset`].
pub struct Typed<T>(pub T);

impl<T> ErasedDataset for Typed<T>
where
    T: Dataset + Send + Sync + 'static,
    T::Error: std::error::Error + Send + Sync + 'static,
{
    fn meta(&self) -> &dyn DatasetMeta {
        &self.0
    }

    fn load_any(&self) -> Result<DynValue, DynError> {
        if self.load_type().is_none() {
            return Err(DynError::Type(format!(
                "dataset of type `{}` cannot be loaded",
                Dataset::type_string(&self.0)
            )));
        }
        self.0.load().map(DynValue::new).map_err(DynError::foreign)
    }

    fn save_any(&self, value: DynValue) -> Result<(), DynError> {
        let given = value.type_info();
        let Some(expected) = self.save_type() else {
            return Err(DynError::Type(format!(
                "dataset of type `{}` cannot be saved",
                Dataset::type_string(&self.0)
            )));
        };
        let item = value.downcast::<T::SaveItem>().map_err(|_| {
            DynError::Type(format!("dataset saves `{expected}`, but was given `{given}`"))
        })?;
        self.0.save(item).map_err(DynError::foreign)
    }

    fn load_type(&self) -> Option<TypeInfo> {
        item_type::<T::LoadItem>()
    }

    fn save_type(&self) -> Option<TypeInfo> {
        item_type::<T::SaveItem>()
    }

    fn as_any(&self) -> &dyn Any {
        &self.0
    }
}
