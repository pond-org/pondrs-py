//! Values whose type is only known at runtime.

use std::any::{Any, TypeId};
use std::fmt;

/// A Rust type, identified at runtime: its [`TypeId`] and its name.
///
/// Equality and hashing use the id only; the name is for messages and stubs.
#[derive(Clone, Copy)]
pub struct TypeInfo {
    pub id: TypeId,
    pub name: &'static str,
}

impl TypeInfo {
    pub fn of<T: 'static + ?Sized>() -> Self {
        Self { id: TypeId::of::<T>(), name: std::any::type_name::<T>() }
    }

    /// Whether this is `T`.
    pub fn is<T: 'static + ?Sized>(&self) -> bool {
        self.id == TypeId::of::<T>()
    }
}

impl PartialEq for TypeInfo {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for TypeInfo {}

impl std::hash::Hash for TypeInfo {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl fmt::Debug for TypeInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

impl fmt::Display for TypeInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

/// A value of a type known only at runtime, with that type's [`TypeInfo`].
///
/// Not `Send`: a value only lives for one node call (load, call, save), on
/// one thread, and requiring `Send` would rule out values such as
/// `plotly::Plot`.
pub struct DynValue {
    value: Box<dyn Any>,
    ty: TypeInfo,
}

impl DynValue {
    pub fn new<T: 'static>(value: T) -> Self {
        Self { value: Box::new(value), ty: TypeInfo::of::<T>() }
    }

    pub fn type_info(&self) -> TypeInfo {
        self.ty
    }

    pub fn is<T: 'static>(&self) -> bool {
        self.ty.is::<T>()
    }

    /// The value itself (not the box), as hooks expect it in
    /// [`DatasetEvent`](pondrs::DatasetEvent)s.
    pub fn as_any(&self) -> &dyn Any {
        &*self.value
    }

    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        self.value.downcast_ref()
    }

    /// The value as a `T`, or `self` back if it is not one.
    pub fn downcast<T: 'static>(self) -> Result<T, Self> {
        let ty = self.ty;
        self.value.downcast::<T>().map(|b| *b).map_err(|value| Self { value, ty })
    }
}

impl fmt::Debug for DynValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DynValue<{}>", self.ty.name)
    }
}

/// The value of a fan-in input or fan-out output: one value per entry, in
/// entry order (see [`Input::EachField`](super::Input::EachField)).
#[derive(Debug, Default)]
pub struct DynMap(pub Vec<(String, DynValue)>);
