//! [`DynError`], the pipeline error type of everything built at runtime.

use pondrs::PondError;

/// The pipeline error type `E` of every dynamic pipeline.
///
/// Errors from foreign code — a Python exception, a registered function's own
/// error type — travel whole in [`Other`](Self::Other), so the layer that
/// raised them can downcast and re-raise them.
#[derive(Debug, thiserror::Error)]
pub enum DynError {
    #[error(transparent)]
    Pond(#[from] PondError),

    #[error(transparent)]
    Other(Box<dyn std::error::Error + Send + Sync>),

    /// A value or dataset of the wrong type, found while building or running.
    #[error("{0}")]
    Type(String),

    /// A dataset config or param value that does not decode.
    #[error("{0}")]
    Config(String),

    /// An error raised inside a node, with the node's name.
    #[error("node '{node}' failed: {source}")]
    Node {
        node: String,
        #[source]
        source: Box<Self>,
    },
}

impl DynError {
    /// Wrap a foreign error, keeping a [`PondError`] as [`Pond`](Self::Pond).
    pub fn foreign<E: std::error::Error + Send + Sync + 'static>(e: E) -> Self {
        let boxed: Box<dyn std::error::Error + Send + Sync> = Box::new(e);
        match boxed.downcast::<PondError>() {
            Ok(p) => Self::Pond(*p),
            Err(other) => match other.downcast::<Self>() {
                Ok(d) => *d,
                Err(other) => Self::Other(other),
            },
        }
    }

    /// The error inside any [`Node`](Self::Node) wrappers.
    pub fn root(&self) -> &Self {
        match self {
            Self::Node { source, .. } => source.root(),
            other => other,
        }
    }

    /// The innermost node name, if the error was raised inside a node.
    pub fn node(&self) -> Option<&str> {
        match self {
            Self::Node { node, source } => Some(source.node().unwrap_or(node)),
            _ => None,
        }
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self.root(), Self::Pond(PondError::Cancelled))
    }
}
