//! A catalog whose structure is only known at runtime.

use std::sync::Arc;

use indexmap::IndexMap;

use super::dataset::ErasedDataset;

/// One node of a runtime catalog tree.
pub enum CatalogNode {
    /// A dataset.
    Leaf(Arc<dyn ErasedDataset>),
    /// A catalog class: fields by name.
    Struct { type_name: String, fields: IndexMap<String, Self> },
    /// An indexed collection (`pd.Indexed`): elements named by index.
    Seq(Vec<Self>),
    /// A templated collection (`pd.Templated`): entries named by key.
    Map(IndexMap<String, Self>),
}

impl CatalogNode {
    fn walk(&self, prefix: &mut String, f: &mut dyn FnMut(&str, &Arc<dyn ErasedDataset>)) {
        let mut child = |prefix: &mut String, key: &str, node: &Self| {
            let len = prefix.len();
            if !prefix.is_empty() {
                prefix.push('.');
            }
            prefix.push_str(key);
            node.walk(prefix, f);
            prefix.truncate(len);
        };
        match self {
            Self::Leaf(ds) => f(prefix, ds),
            Self::Struct { fields: entries, .. } | Self::Map(entries) => {
                for (key, node) in entries {
                    child(prefix, key, node);
                }
            }
            Self::Seq(items) => {
                for (i, node) in items.iter().enumerate() {
                    child(prefix, &i.to_string(), node);
                }
            }
        }
    }
}

/// A catalog (or params) built at runtime.
///
/// Implements [`pondrs::DatasetCatalog`] directly: it reports each leaf with
/// its dotted name (`epochs.3.weights`) and the id of the inner dataset —
/// the id nodes reference. It is deliberately **not** `Serialize`, which
/// would conflict with pondrs' blanket implementation for `Serialize` types.
pub struct DynCatalog(pub CatalogNode);

/// A runtime params collection: a [`DynCatalog`] whose leaves are params.
pub type DynParams = DynCatalog;

impl DynCatalog {
    pub fn empty() -> Self {
        Self(CatalogNode::Map(IndexMap::new()))
    }

    /// Every dataset with its dotted name, in walk order.
    pub fn leaves(&self) -> Vec<(String, Arc<dyn ErasedDataset>)> {
        let mut out = Vec::new();
        self.for_each_leaf(&mut |name, ds| out.push((name.to_owned(), Arc::clone(ds))));
        out
    }

    pub fn for_each_leaf(&self, f: &mut dyn FnMut(&str, &Arc<dyn ErasedDataset>)) {
        self.0.walk(&mut String::new(), f);
    }

    /// The dataset at a dotted name.
    pub fn get(&self, name: &str) -> Option<Arc<dyn ErasedDataset>> {
        let mut found = None;
        self.for_each_leaf(&mut |n, ds| {
            if n == name {
                found = Some(Arc::clone(ds));
            }
        });
        found
    }
}

impl pondrs::DatasetCatalog for DynCatalog {
    fn for_each_dataset(&self, f: &mut dyn FnMut(&str, usize)) {
        self.for_each_leaf(&mut |name, ds| f(name, ds.id()));
    }
}
