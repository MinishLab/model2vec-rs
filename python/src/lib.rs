use std::any::Any;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, OnceLock};

use model2vec_rs::model::{DEFAULT_MAX_LENGTH, SharedSlice, StaticModel as RustStaticModel, StaticTokenizer};
use model2vec_rs::sparse::{SparseConfig, SparseRows, SparseStaticModel as RustSparseStaticModel};
use ndarray::{Array1, Array2, ArrayView, Dimension, Ix1, Ix2};
use numpy::{
    Element, IntoPyArray, PyArray, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMemoryView};
use rayon::{ThreadPool, ThreadPoolBuilder};

/// The id of the process that imported the module.
static IMPORT_PID: OnceLock<u32> = OnceLock::new();

/// A thread pool built in a forked child, and the child's process id.
struct ChildPool {
    pid: u32,
    pool: ThreadPool,
}

/// The pool of the latest process to build one. Pools are never freed, so a
/// pointer loaded from here stays valid.
static CHILD_POOL: AtomicPtr<ChildPool> = AtomicPtr::new(ptr::null_mut());

/// The pool of the forked child `pid`, shared by all its threads.
fn child_pool(pid: u32) -> &'static ThreadPool {
    loop {
        let current = CHILD_POOL.load(Ordering::Acquire);
        // SAFETY: non-null pointers in `CHILD_POOL` come from `Box::into_raw` and are never freed.
        if let Some(child) = unsafe { current.as_ref() }
            && child.pid == pid
        {
            return &child.pool;
        }
        let pool = ThreadPoolBuilder::new().build().expect("failed to build thread pool");
        let fresh = Box::into_raw(Box::new(ChildPool { pid, pool }));
        match CHILD_POOL.compare_exchange(current, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // SAFETY: `fresh` is now in `CHILD_POOL`, which never frees it.
            Ok(_) => return unsafe { &(*fresh).pool },
            // SAFETY: `fresh` was never published, so no other reference to it exists.
            Err(_) => drop(unsafe { Box::from_raw(fresh) }),
        }
    }
}

/// Run `f` without the GIL. In a forked child, whose copy of rayon's global
/// pool has no threads, `f` runs in a pool built in the child.
fn detach<T: Send>(py: Python<'_>, f: impl FnOnce() -> T + Send) -> T {
    py.detach(|| {
        let pid = std::process::id();
        if IMPORT_PID.get().is_none_or(|&import_pid| import_pid == pid) {
            return f();
        }
        child_pool(pid).install(f)
    })
}

/// The data of a C-contiguous NumPy array over a read-only buffer, which it keeps alive.
struct NumpySlice<T> {
    _array: Py<PyAny>,
    data: *const T,
    len: usize,
}

unsafe impl<T: Sync> Send for NumpySlice<T> {}
unsafe impl<T: Sync> Sync for NumpySlice<T> {}

impl<T> AsRef<[T]> for NumpySlice<T> {
    fn as_ref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }
}

/// Memory owned by a model, kept alive by the read-only NumPy views of it.
#[pyclass(module = "model2vec_rs", name = "_SharedBuffer", frozen)]
struct SharedBuffer {
    _data: Box<dyn Any + Send + Sync>,
}

/// A read-only NumPy view of `data` with the given shape, which keeps `data` alive.
fn read_only_view<T: Element + Send + Sync + 'static, D: Dimension>(
    py: Python<'_>,
    data: &SharedSlice<T>,
    shape: D,
) -> PyResult<Py<PyAny>> {
    let view = ArrayView::from_shape(shape, (**data).as_ref()).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let owner = Bound::new(
        py,
        SharedBuffer {
            _data: Box::new(Arc::clone(data)),
        },
    )?;
    let array = unsafe { PyArray::borrow_from_array(&view, owner.into_any()) };
    let kwargs = PyDict::new(py);
    kwargs.set_item("write", false)?;
    array.call_method("setflags", (), Some(&kwargs))?;
    Ok(array.into_any().unbind())
}

/// Whether the memory of an array can never be written to: its root buffer is `bytes`, a read-only `mmap`,
/// or memory owned by a model.
fn is_immutable(array: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = array.py();
    let mut current = array.clone();
    loop {
        let base = if current.is_instance_of::<PyUntypedArray>() {
            current.getattr(intern!(py, "base"))?
        } else if current.is_instance_of::<PyMemoryView>() {
            current.getattr(intern!(py, "obj"))?
        } else {
            break;
        };
        if base.is_none() {
            return Ok(false);
        }
        current = base;
    }
    if current.is_exact_instance_of::<PyBytes>() || current.is_instance_of::<SharedBuffer>() {
        return Ok(true);
    }
    let mmap = py.import(intern!(py, "mmap"))?.getattr(intern!(py, "mmap"))?;
    if !current.is_instance(&mmap)? {
        return Ok(false);
    }
    PyMemoryView::from(&current)?
        .getattr(intern!(py, "readonly"))?
        .extract()
}

/// Share the data of a C-contiguous array over a read-only buffer without copying it, or copy any other
/// array.
fn shared_slice<T: Element + Copy + Sync + Send + 'static, D: Dimension>(
    array: &PyReadonlyArray<'_, T, D>,
) -> PyResult<SharedSlice<T>> {
    let shareable = array.is_c_contiguous() && is_immutable(array.as_any())?;
    Ok(match array.as_slice() {
        Ok(data) if shareable => Arc::new(NumpySlice {
            _array: array.as_any().clone().unbind(),
            data: data.as_ptr(),
            len: data.len(),
        }),
        _ => Arc::new(array.as_array().iter().copied().collect::<Vec<T>>()),
    })
}

#[derive(FromPyObject)]
enum Sentences {
    Single(String),
    Many(Vec<String>),
}

#[derive(FromPyObject)]
enum EmbeddingArray<'py> {
    F32(PyReadonlyArray2<'py, f32>),
    I8(PyReadonlyArray2<'py, i8>),
}

impl EmbeddingArray<'_> {
    fn dim(&self) -> (usize, usize) {
        match self {
            Self::F32(array) => array.as_array().dim(),
            Self::I8(array) => array.as_array().dim(),
        }
    }
}

enum MaxLength {
    Unset,
    Set(Option<usize>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for MaxLength {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(Self::Set(obj.extract()?))
    }
}

impl MaxLength {
    fn or(self, default: Option<usize>) -> Option<usize> {
        match self {
            Self::Unset => default,
            Self::Set(max_length) => max_length,
        }
    }
}

/// Static embedding model for Model2Vec.
#[pyclass(module = "model2vec_rs", name = "StaticModel", frozen)]
struct StaticModel {
    model: RustStaticModel,
    embeddings: Option<Py<PyAny>>,
    weights: Option<Py<PyAny>>,
}

#[pymethods]
impl StaticModel {
    /// Load a Model2Vec model from a local folder or the Hugging Face Hub.
    ///
    /// Args:
    ///     path: Hugging Face repo id or path to a local model folder, as a string or path-like object.
    ///     token: Optional Hugging Face token for private models.
    ///     normalize: Override the normalization setting from the model config.
    ///     subfolder: Optional subfolder within the repo or folder.
    ///     max_length: Override the default maximum number of tokens per sentence used by `encode`,
    ///         or None for no limit. If not passed, the value from the model config is used (512 if unset).
    #[staticmethod]
    #[pyo3(signature = (path, token=None, normalize=None, subfolder=None, max_length=MaxLength::Unset))]
    fn from_pretrained(
        py: Python<'_>,
        path: PathBuf,
        token: Option<&str>,
        normalize: Option<bool>,
        subfolder: Option<&str>,
        max_length: MaxLength,
    ) -> PyResult<Self> {
        let model = detach(py, || {
            RustStaticModel::from_pretrained(path, token, normalize, subfolder)
        })?;
        let max_length = max_length.or(model.max_length());
        Ok(Self {
            model: model.with_max_length(max_length),
            embeddings: None,
            weights: None,
        })
    }

    /// Build a model from in-memory data.
    ///
    /// `embeddings` and `weights` are copied, unless they are C-contiguous arrays over memory that cannot be
    /// written to, such as `np.frombuffer(bytes)`, `np.load(..., mmap_mode="r")`, or the `embeddings` and
    /// `weights` of another model: those are shared with the model instead.
    ///
    /// Args:
    ///     tokenizer: The tokenizer serialized as a JSON string.
    ///     embeddings: A float32 or int8 array of shape (rows, dim).
    ///     normalize: Whether to L2-normalize output embeddings.
    ///     weights: Optional float32 per-token weights, indexed by token id.
    ///     token_mapping: Optional int64 mapping from token id to embedding row.
    ///     max_length: The default maximum number of tokens per sentence used by `encode`, or None for no limit.
    #[staticmethod]
    #[pyo3(signature = (tokenizer, embeddings, normalize=false, weights=None, token_mapping=None, max_length=Some(DEFAULT_MAX_LENGTH)))]
    fn from_arrays(
        py: Python<'_>,
        tokenizer: &str,
        embeddings: EmbeddingArray<'_>,
        normalize: bool,
        weights: Option<PyReadonlyArray1<'_, f32>>,
        token_mapping: Option<PyReadonlyArray1<'_, i64>>,
        max_length: Option<usize>,
    ) -> PyResult<Self> {
        let tokenizer = tokenizers::from_str(tokenizer)
            .map_err(|e| PyValueError::new_err(format!("failed to load tokenizer: {e}")))?;
        let (rows, cols) = embeddings.dim();
        let vocab_size = tokenizer
            .get_vocab(true)
            .map(|(_, id)| id)
            .max()
            .map_or(0, |id| id as usize + 1);
        let token_mapping = token_mapping
            .map(|mapping| {
                mapping
                    .as_array()
                    .iter()
                    .map(|&row| {
                        usize::try_from(row)
                            .ok()
                            .filter(|&row| row < rows)
                            .ok_or_else(|| PyValueError::new_err(format!("token_mapping entry {row} is out of range")))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        match &token_mapping {
            Some(mapping) if mapping.len() < vocab_size => {
                return Err(PyValueError::new_err(format!(
                    "token_mapping has {} entries, but the tokenizer has {vocab_size} tokens",
                    mapping.len()
                )));
            }
            None if rows < vocab_size => {
                return Err(PyValueError::new_err(format!(
                    "embeddings has {rows} rows, but the tokenizer has {vocab_size} tokens"
                )));
            }
            _ => {}
        }
        if let Some(weights) = &weights
            && weights.as_array().len() < vocab_size
        {
            return Err(PyValueError::new_err(format!(
                "weights has {} entries, but the tokenizer has {vocab_size} tokens",
                weights.as_array().len()
            )));
        }
        let weights = weights.map(|w| shared_slice(&w)).transpose()?;
        let weights_view = weights
            .as_ref()
            .map(|w| read_only_view(py, w, Ix1((**w).as_ref().len())))
            .transpose()?;
        let token_mapping = token_mapping.map(|m| Arc::new(m) as SharedSlice<usize>);
        let (model, embeddings_view) = match embeddings {
            EmbeddingArray::F32(array) => {
                let data = shared_slice(&array)?;
                let view = read_only_view(py, &data, Ix2(rows, cols))?;
                let model =
                    RustStaticModel::from_shared(tokenizer, data, rows, cols, normalize, weights, token_mapping)?;
                (model, view)
            }
            EmbeddingArray::I8(array) => {
                let data = shared_slice(&array)?;
                let view = read_only_view(py, &data, Ix2(rows, cols))?;
                let model =
                    RustStaticModel::from_shared_i8(tokenizer, data, rows, cols, normalize, weights, token_mapping)?;
                (model, view)
            }
        };
        Ok(Self {
            model: model.with_max_length(max_length),
            embeddings: Some(embeddings_view),
            weights: weights_view,
        })
    }

    /// Encode one or more sentences into embeddings.
    ///
    /// Args:
    ///     sentences: A single string or a sequence of strings.
    ///     max_length: Maximum number of tokens per sentence, or None for no limit. If not passed, the
    ///         model's `max_length` is used.
    ///     batch_size: Number of sentences encoded per parallel pass, or None to encode all at once.
    ///     normalize: Whether to L2-normalize the embeddings, or None to use the model's setting.
    ///
    /// Returns:
    ///     A float32 array of shape (dim,) for a single string, or (n, dim) for a sequence.
    #[pyo3(signature = (sentences, max_length=MaxLength::Unset, batch_size=None, normalize=None))]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        sentences: Sentences,
        max_length: MaxLength,
        batch_size: Option<usize>,
        normalize: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let max_length = max_length.or(self.model.max_length());
        if batch_size == Some(0) {
            return Err(PyValueError::new_err("batch_size must be greater than 0"));
        }
        let dim = self.model.dim();
        match sentences {
            Sentences::Single(sentence) => {
                let embedding = detach(py, || {
                    self.model
                        .encode_flat_with_args(std::slice::from_ref(&sentence), max_length, normalize)
                });
                Ok(embedding.into_pyarray(py).into_any())
            }
            Sentences::Many(sentences) => {
                let flat = detach(py, || match batch_size {
                    None => self.model.encode_flat_with_args(&sentences, max_length, normalize),
                    Some(batch_size) => {
                        let mut flat = Vec::with_capacity(sentences.len() * dim);
                        for batch in sentences.chunks(batch_size) {
                            flat.extend(self.model.encode_flat_with_args(batch, max_length, normalize));
                        }
                        flat
                    }
                });
                let array = Array2::from_shape_vec((sentences.len(), dim), flat)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Ok(array.into_pyarray(py).into_any())
            }
        }
    }

    /// The model's tokenizer, which shares its state with the model.
    #[getter]
    fn tokenizer(&self) -> PyTokenizer {
        PyTokenizer {
            tokenizer: self.model.tokenizer(),
        }
    }

    /// The embedding dimension.
    #[getter]
    fn dim(&self) -> usize {
        self.model.dim()
    }

    /// Whether the model L2-normalizes its embeddings by default.
    #[getter]
    fn normalize(&self) -> bool {
        self.model.normalize()
    }

    /// The default maximum number of tokens per sentence used by `encode`, or None for no limit.
    #[getter]
    fn max_length(&self) -> Option<usize> {
        self.model.max_length()
    }

    /// The embedding table of a model built with `from_arrays`, as a read-only array over the model's
    /// memory, or None for a model loaded with `from_pretrained`.
    #[getter]
    fn embeddings(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.embeddings.as_ref().map(|array| array.clone_ref(py))
    }

    /// The token weights of a model built with `from_arrays`, as a read-only array over the model's
    /// memory, or None if the model has none or was loaded with `from_pretrained`.
    #[getter]
    fn weights(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.weights.as_ref().map(|array| array.clone_ref(py))
    }

    fn __repr__(&self) -> String {
        format!("StaticModel(dim={})", self.model.dim())
    }
}

/// A shared slice of `i32` read as `u32`, which has the same size and alignment.
struct AsU32(SharedSlice<i32>);

impl AsRef<[u32]> for AsU32 {
    fn as_ref(&self) -> &[u32] {
        let data = (*self.0).as_ref();
        unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u32>(), data.len()) }
    }
}

/// The column indices of a model's codes, read as `i32`, which keeps the model alive.
struct ModelIndices(RustSparseStaticModel);

impl AsRef<[i32]> for ModelIndices {
    fn as_ref(&self) -> &[i32] {
        let indices = self.0.indices();
        unsafe { std::slice::from_raw_parts(indices.as_ptr().cast::<i32>(), indices.len()) }
    }
}

/// The values of a model's codes, which keeps the model alive.
struct ModelData(RustSparseStaticModel);

impl AsRef<[f32]> for ModelData {
    fn as_ref(&self) -> &[f32] {
        self.0.data()
    }
}

type CsrArrays<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

/// A parameter passed to an encode method, or else the one in the model's config.
fn resolve(
    name: &str,
    value: Option<f64>,
    config: Option<&SparseConfig>,
    field: fn(&SparseConfig) -> f64,
) -> PyResult<f64> {
    value.or(config.map(field)).ok_or_else(|| {
        PyValueError::new_err(format!(
            "`{name}` must be passed for a model that was not loaded with `from_pretrained`"
        ))
    })
}

fn index_array<'py, T: Element, U: Copy>(py: Python<'py>, values: Vec<U>, cast: impl Fn(U) -> T) -> Bound<'py, PyAny> {
    Array1::from_iter(values.into_iter().map(cast))
        .into_pyarray(py)
        .into_any()
}

/// The CSR arrays of `rows`, with int32 indices and indptr when every offset fits in int32, as SciPy builds
/// them, and int64 for both otherwise, so SciPy can use them without converting either.
fn csr_arrays(py: Python<'_>, rows: SparseRows) -> CsrArrays<'_> {
    let data = Array1::from_vec(rows.data).into_pyarray(py).into_any();
    if rows.indptr.last().is_none_or(|&nnz| i32::try_from(nnz).is_ok()) {
        (
            data,
            index_array(py, rows.indices, |index| index as i32),
            index_array(py, rows.indptr, |offset| offset as i32),
        )
    } else {
        (
            data,
            index_array(py, rows.indices, i64::from),
            index_array(py, rows.indptr, |offset| offset as i64),
        )
    }
}

#[derive(FromPyObject)]
enum IndexArray<'py> {
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
}

impl IndexArray<'_> {
    fn to_vec<T: TryFrom<i64>>(&self) -> Option<Vec<T>> {
        match self {
            Self::I32(array) => array
                .as_array()
                .iter()
                .map(|&v| T::try_from(i64::from(v)).ok())
                .collect(),
            Self::I64(array) => array.as_array().iter().map(|&v| T::try_from(v).ok()).collect(),
        }
    }
}

/// Sparse static model for Model2Vec, which encodes queries and documents into sparse vectors over the tokens
/// of its vocabulary.
///
/// Each token has a sparse code over the tokens of the vocabulary, a row of a square CSR matrix. A document is
/// the summed codes of its tokens to the power `pool_exponent`, divided by its length to the power
/// `length_exponent`, and saturated as BM25 does with b = 0. Its length is the sum of its tokens' own code
/// values. A query token only activates itself: a query is the square root of its token counts, multiplied by
/// the query weight of each token, which is its own code value to the power `norm_coefficient`, or 0 if that
/// value is 0.
#[pyclass(module = "model2vec_rs", name = "SparseStaticModel", frozen)]
struct SparseStaticModel {
    model: RustSparseStaticModel,
    indices: Py<PyAny>,
    data: Py<PyAny>,
}

#[pymethods]
impl SparseStaticModel {
    /// Load a sparse model from a local folder or the Hugging Face Hub, with its encoding parameters from its
    /// `config.json`.
    ///
    /// Args:
    ///     path: Hugging Face repo id or path to a local model folder, as a string or path-like object.
    ///     token: Optional Hugging Face token for private models.
    ///     subfolder: Optional subfolder within the repo or folder.
    #[staticmethod]
    #[pyo3(signature = (path, token=None, subfolder=None))]
    fn from_pretrained(py: Python<'_>, path: PathBuf, token: Option<&str>, subfolder: Option<&str>) -> PyResult<Self> {
        let model = detach(py, || RustSparseStaticModel::from_pretrained(path, token, subfolder))
            .map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        if i32::try_from(model.dim()).is_err() {
            return Err(PyValueError::new_err(
                "the codes have more columns than int32 can index",
            ));
        }
        let indices = Arc::new(ModelIndices(model.clone())) as SharedSlice<i32>;
        let data = Arc::new(ModelData(model.clone())) as SharedSlice<f32>;
        Ok(Self {
            indices: read_only_view(py, &indices, Ix1(model.indices().len()))?,
            data: read_only_view(py, &data, Ix1(model.data().len()))?,
            model,
        })
    }

    /// The encoding parameters from the model's `config.json`, as a dict with `max_length`, `k1`,
    /// `norm_coefficient`, `length_exponent` and `pool_exponent`, or None if the model was not loaded with
    /// `from_pretrained`.
    #[getter]
    fn config<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(config) = self.model.config() else {
            return Ok(None);
        };
        let dict = PyDict::new(py);
        dict.set_item("max_length", config.max_length)?;
        dict.set_item("k1", config.k1)?;
        dict.set_item("norm_coefficient", config.norm_coefficient)?;
        dict.set_item("length_exponent", config.length_exponent)?;
        dict.set_item("pool_exponent", config.pool_exponent)?;
        Ok(Some(dict))
    }

    /// Build a model from a `tokenizer.json` string and the CSR arrays of its codes.
    ///
    /// C-contiguous `indices` and `data` over a read-only buffer (`bytes`, a read-only `mmap`, or the arrays
    /// of another model) are shared without copying; other arrays are copied.
    ///
    /// Args:
    ///     tokenizer: The `tokenizer.json` content.
    ///     indptr: The int32 or int64 row offsets of the codes, with one entry more than there are rows.
    ///     indices: The int32 or int64 column of each value, in a square matrix with a row for every token ID.
    ///         int64 indices are always copied.
    ///     data: The finite, non-negative values of the codes.
    #[staticmethod]
    fn from_arrays(
        py: Python<'_>,
        tokenizer: &str,
        indptr: IndexArray<'_>,
        indices: IndexArray<'_>,
        data: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Self> {
        let indptr: Vec<usize> = indptr
            .to_vec()
            .ok_or_else(|| PyValueError::new_err("indptr must be non-negative"))?;
        let indices: SharedSlice<i32> = match &indices {
            IndexArray::I32(array) => {
                if array.as_array().iter().any(|&index| index < 0) {
                    return Err(PyValueError::new_err("indices must be non-negative"));
                }
                shared_slice(array)?
            }
            IndexArray::I64(_) => Arc::new(
                indices
                    .to_vec::<i32>()
                    .filter(|indices| indices.iter().all(|&index| index >= 0))
                    .ok_or_else(|| PyValueError::new_err("indices must be non-negative and fit in int32"))?,
            ),
        };
        let data = shared_slice(&data)?;
        let indices_view = read_only_view(py, &indices, Ix1((*indices).as_ref().len()))?;
        let data_view = read_only_view(py, &data, Ix1((*data).as_ref().len()))?;
        let indices = Arc::new(AsU32(indices)) as SharedSlice<u32>;
        let model = detach(py, || {
            let tokenizer = StaticTokenizer::from_bytes(tokenizer)?;
            RustSparseStaticModel::from_shared_csr(tokenizer, indptr, indices, data)
        });
        Ok(Self {
            model: model.map_err(|e| PyValueError::new_err(e.to_string()))?,
            indices: indices_view,
            data: data_view,
        })
    }

    /// The column indices of the codes, as a read-only int32 array over the model's memory.
    #[getter]
    fn indices(&self, py: Python<'_>) -> Py<PyAny> {
        self.indices.clone_ref(py)
    }

    /// The values of the codes, as a read-only float32 array over the model's memory.
    #[getter]
    fn data(&self, py: Python<'_>) -> Py<PyAny> {
        self.data.clone_ref(py)
    }

    /// Encode one or more queries into sparse vectors.
    ///
    /// Each sentence is cut and tokenized as in `Tokenizer.tokenize`. Parameters that are not passed come from
    /// the model's config, for a model loaded with `from_pretrained`; `max_length` is otherwise None, for no
    /// limit, and `norm_coefficient` must be passed.
    ///
    /// Returns:
    ///     A tuple `(data, indices, indptr)` of the arrays of a CSR matrix with a row per sentence and sorted
    ///     indices. `data` is float32; `indices` and `indptr` are int32, or both int64 if there are more values
    ///     than int32 can count.
    #[pyo3(signature = (sentences, max_length=MaxLength::Unset, *, norm_coefficient=None))]
    fn encode_query<'py>(
        &self,
        py: Python<'py>,
        sentences: Sentences,
        max_length: MaxLength,
        norm_coefficient: Option<f64>,
    ) -> PyResult<CsrArrays<'py>> {
        let config = self.model.config();
        let max_length = max_length.or(config.and_then(|c| c.max_length));
        let norm_coefficient = resolve("norm_coefficient", norm_coefficient, config, |c| c.norm_coefficient)?;
        let rows = detach(py, || match &sentences {
            Sentences::Single(sentence) => {
                self.model
                    .encode_query(std::slice::from_ref(sentence), max_length, norm_coefficient)
            }
            Sentences::Many(sentences) => self.model.encode_query(sentences, max_length, norm_coefficient),
        });
        Ok(csr_arrays(py, rows.map_err(|e| PyValueError::new_err(e.to_string()))?))
    }

    /// Encode one or more documents into sparse vectors.
    ///
    /// Each sentence is cut and tokenized as in `Tokenizer.tokenize`. Parameters that are not passed come from
    /// the model's config, for a model loaded with `from_pretrained`; `max_length` is otherwise None, for no
    /// limit, and `k1`, `length_exponent` and `pool_exponent` must be passed.
    ///
    /// Returns:
    ///     A tuple `(data, indices, indptr)` of the arrays of a CSR matrix with a row per sentence and sorted
    ///     indices. `data` is float32; `indices` and `indptr` are int32, or both int64 if there are more values
    ///     than int32 can count.
    #[pyo3(signature = (sentences, max_length=MaxLength::Unset, *, k1=None, length_exponent=None, pool_exponent=None))]
    fn encode_document<'py>(
        &self,
        py: Python<'py>,
        sentences: Sentences,
        max_length: MaxLength,
        k1: Option<f64>,
        length_exponent: Option<f64>,
        pool_exponent: Option<f64>,
    ) -> PyResult<CsrArrays<'py>> {
        let config = self.model.config();
        let max_length = max_length.or(config.and_then(|c| c.max_length));
        let k1 = resolve("k1", k1, config, |c| c.k1)?;
        let length_exponent = resolve("length_exponent", length_exponent, config, |c| c.length_exponent)?;
        let pool_exponent = resolve("pool_exponent", pool_exponent, config, |c| c.pool_exponent)?;
        let rows = detach(py, || match &sentences {
            Sentences::Single(sentence) => self.model.encode_document(
                std::slice::from_ref(sentence),
                max_length,
                k1,
                length_exponent,
                pool_exponent,
            ),
            Sentences::Many(sentences) => {
                self.model
                    .encode_document(sentences, max_length, k1, length_exponent, pool_exponent)
            }
        });
        Ok(csr_arrays(py, rows.map_err(|e| PyValueError::new_err(e.to_string()))?))
    }

    /// The model's tokenizer, which shares its state with the model.
    #[getter]
    fn tokenizer(&self) -> PyTokenizer {
        PyTokenizer {
            tokenizer: self.model.tokenizer(),
        }
    }

    /// The number of rows and columns of the codes.
    #[getter]
    fn dim(&self) -> usize {
        self.model.dim()
    }

    fn __repr__(&self) -> String {
        format!("SparseStaticModel(dim={})", self.model.dim())
    }
}

/// The tokenizer of a Model2Vec model, producing the token IDs that the model pools.
#[pyclass(module = "model2vec_rs", name = "Tokenizer", frozen)]
struct PyTokenizer {
    tokenizer: StaticTokenizer,
}

#[pymethods]
impl PyTokenizer {
    /// Load a tokenizer from a `tokenizer.json` string.
    #[staticmethod]
    fn from_str(py: Python<'_>, tokenizer: &str) -> PyResult<Self> {
        let tokenizer = detach(py, || StaticTokenizer::from_bytes(tokenizer))?;
        Ok(Self { tokenizer })
    }

    /// Load a tokenizer from a `tokenizer.json` file.
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let tokenizer = detach(py, || StaticTokenizer::from_file(path))?;
        Ok(Self { tokenizer })
    }

    /// Tokenize one or more sentences into flat token IDs and offsets.
    ///
    /// With a `max_length`, each sentence is first cut to its first `max_length * median_token_length`
    /// characters, whitespace included, and its token IDs are then cut to the first `max_length`. The
    /// character cut can leave fewer than `max_length` IDs, or none: a sentence that starts with that many
    /// spaces gives no IDs, even if words follow.
    ///
    /// Special tokens such as `[CLS]` and `[SEP]` are not added around the sentence, but special tokens
    /// written in the sentence itself are kept as their IDs. Only the unk token is removed.
    ///
    /// Args:
    ///     sentences: A single string or a sequence of strings.
    ///     max_length: Maximum number of tokens per sentence, or None to cut neither characters nor tokens.
    ///
    /// Returns:
    ///     A tuple `(ids, offsets)` of an int32 array of all token IDs and an int64 array of
    ///     `len(sentences) + 1` offsets: the IDs of sentence `i` are `ids[offsets[i]:offsets[i + 1]]`.
    #[pyo3(signature = (sentences, max_length=None))]
    fn tokenize<'py>(
        &self,
        py: Python<'py>,
        sentences: Sentences,
        max_length: Option<usize>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (ids, offsets) = detach(py, || {
            let (ids, offsets) = match &sentences {
                Sentences::Single(sentence) => self.tokenizer.tokenize_flat(std::slice::from_ref(sentence), max_length),
                Sentences::Many(sentences) => self.tokenizer.tokenize_flat(sentences, max_length),
            };
            let ids: Vec<i32> = ids.into_iter().map(|id| id as i32).collect();
            let offsets: Vec<i64> = offsets.into_iter().map(|offset| offset as i64).collect();
            (ids, offsets)
        });
        Ok((
            Array1::from_vec(ids).into_pyarray(py).into_any(),
            Array1::from_vec(offsets).into_pyarray(py).into_any(),
        ))
    }

    /// Median char length of the vocabulary's tokens. With a `max_length`, sentences are cut to `max_length`
    /// times this many characters before tokenizing.
    #[getter]
    fn median_token_length(&self) -> usize {
        self.tokenizer.median_token_length()
    }

    /// The ID of the unk token, which is left out of the token IDs, or None if there is none.
    #[getter]
    fn unk_token_id(&self) -> Option<usize> {
        self.tokenizer.unk_token_id()
    }

    /// One past the largest token ID the tokenizer can produce.
    #[getter]
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Which implementation the tokenizer uses: "wordpiece" for the custom WordPiece tokenizer, or
    /// "tokenizers" for the `tokenizers` crate.
    #[getter]
    fn backend(&self) -> &'static str {
        self.tokenizer.backend().as_str()
    }

    fn __repr__(&self) -> String {
        format!(
            "Tokenizer(vocab_size={}, backend='{}')",
            self.tokenizer.vocab_size(),
            self.tokenizer.backend().as_str()
        )
    }
}

#[pymodule]
#[pyo3(name = "model2vec_rs")]
fn model2vec_rs_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StaticModel>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_class::<SparseStaticModel>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    IMPORT_PID.get_or_init(std::process::id);
    Ok(())
}
