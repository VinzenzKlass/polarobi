//! gurobipy handles for elements added through the C API.
//!
//! gurobipy keeps one handle per variable and constraint in a list next to Gurobi's model, and
//! reads every entry on `update()`. Creating the handles here saves the Python loop around the
//! constructor; the constructor itself is gurobipy's and costs the same as in `Model.addVars`.

use std::ffi::c_int;
use std::panic;
use std::thread;

use pyo3::prelude::*;
use pyo3::types::PyList;

pyo3::create_exception!(
    polarobi,
    ModelIntegrityError,
    pyo3::exceptions::PyRuntimeError
);

/// Below this many elements a thread costs more than the overlap it buys.
const OVERLAP_MIN: usize = 1 << 14;

/// Append `cls(cmodel, i)` for every `i` in `start..start + count` to gurobipy's list `pool`.
/// The handles are created first and appended after, so a failure leaves `pool` unchanged.
#[pyfunction]
pub fn register(
    pool: &Bound<'_, PyList>,
    cls: &Bound<'_, PyAny>,
    cmodel: &Bound<'_, PyAny>,
    start: usize,
    count: usize,
) -> PyResult<()> {
    append(pool, create(cls, cmodel, start, count)?)
}

fn create<'py>(
    cls: &Bound<'py, PyAny>,
    cmodel: &Bound<'py, PyAny>,
    start: usize,
    count: usize,
) -> PyResult<Bound<'py, PyList>> {
    // Calling list() propagates allocation errors; PyList::new panics on allocation failure.
    let list = cls.py().get_type::<PyList>();
    let batch = list.call0()?.cast_into::<PyList>()?;
    for i in start..start + count {
        batch.append(cls.call1((cmodel, i))?)?;
    }
    Ok(batch)
}

fn append<'py>(pool: &Bound<'py, PyList>, batch: Bound<'py, PyList>) -> PyResult<()> {
    let start = pool.len();
    pool.set_slice(start, start, &batch)
}

/// A Gurobi call that may run on another thread, built only through the `unsafe` [`Self::new`].
///
/// The call deliberately does not run on the calling thread for large calls: Gurobi allows any
/// thread to use a model as long as no two use it at once, and the calling thread keeps the GIL
/// to create handles meanwhile, so no Python state crosses threads. Like gurobipy itself, this
/// assumes the user does not drive one model from several Python threads at once.
pub struct GurobiCall<F>(F);

// SAFETY: `new`'s contract: the closure captures no Python objects, only raw pointers and plain
// data that nothing else touches until it returns, so moving it to one other thread is sound.
unsafe impl<F> Send for GurobiCall<F> {}

impl<F: FnOnce() -> c_int> GurobiCall<F> {
    /// # Safety
    ///
    /// `call` must not capture Python objects (`Bound`, `Py`, `Python`) or anything else that is
    /// not safe to use from another thread, and everything it points into must stay alive and
    /// unmodified by other code until it returns. It may run on a thread other than the caller's.
    pub unsafe fn new(call: F) -> Self {
        Self(call)
    }

    fn run(self) -> c_int {
        (self.0)()
    }
}

/// Run `call`, which adds `count` elements, and register their handles `cls(cmodel, i)` in `pool`
/// if `pool` and `cls` are given. Handle creation needs the GIL and the Gurobi call does not, so
/// for large calls the two run at the same time; the handles are appended only once the call
/// succeeds. Returns the call's return code.
pub fn with_handles<F: FnOnce() -> c_int>(
    cmodel: &Bound<'_, PyAny>,
    handles: Option<(&Bound<'_, PyList>, &Bound<'_, PyAny>)>,
    count: usize,
    call: GurobiCall<F>,
) -> PyResult<c_int> {
    let Some((pool, cls)) = handles else {
        return Ok(call.run());
    };
    let start = pool.len();
    let (rc, created) = if count < OVERLAP_MIN {
        let handles = create(cls, cmodel, start, count)?;
        (call.run(), Ok(handles))
    } else {
        thread::scope(|s| {
            let worker = s.spawn(move || call.run());
            let created = create(cls, cmodel, start, count);
            let rc = worker.join().unwrap_or_else(|p| panic::resume_unwind(p));
            (rc, created)
        })
    };
    if rc == 0 {
        created
            .and_then(|handles| append(pool, handles))
            .map_err(|cause| {
                let error = ModelIntegrityError::new_err(
                    "Gurobi modified the model but handle registration failed; discard the model",
                );
                error.set_cause(pool.py(), Some(cause));
                error
            })?;
        // Nothing else may add to gurobipy's list while its new elements are being added.
        debug_assert_eq!(
            pool.len(),
            start + count,
            "handle pool changed during the call"
        );
    }
    Ok(rc)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pyo3::exceptions::PyMemoryError;

    use super::*;

    // Start with two existing handles. The stand-in constructor returns the new index.
    fn run(count: usize, fail_at: Option<usize>, rc: c_int, calls: usize) -> PyResult<c_int> {
        Python::initialize();
        Python::attach(|py| {
            let pool = PyList::new(py, [0, 1])?;
            let module = PyModule::from_code(
                py,
                c"def handle(stop, i):
    if i == stop:
        raise MemoryError('handle allocation')
    return i
",
                c"handles.py",
                c"test_handles",
            )?;
            let cls = module.getattr("handle")?;
            let stop = fail_at.into_pyobject(py)?;
            let invoked = AtomicUsize::new(0);
            // SAFETY: the closure only reads the return code and increments a scoped atomic.
            let call = unsafe {
                GurobiCall::new(|| {
                    invoked.fetch_add(1, Ordering::Relaxed);
                    rc
                })
            };
            let result = with_handles(&stop, Some((&pool, &cls)), count, call);
            assert_eq!(invoked.load(Ordering::Relaxed), calls);
            let end = if matches!(result, Ok(0)) {
                2 + count
            } else {
                2
            };
            assert_eq!(pool.extract::<Vec<usize>>()?, (0..end).collect::<Vec<_>>());
            result
        })
    }

    #[test]
    fn publishes_the_complete_batch_only_on_success() {
        for n in [0, 1, OVERLAP_MIN - 1, OVERLAP_MIN] {
            for rc in [0, 17] {
                assert_eq!(run(n, None, rc, 1).unwrap(), rc);
            }
        }
    }

    #[test]
    fn constructor_failure_prevents_small_native_calls() {
        let n = OVERLAP_MIN - 1;
        for index in [2, 2 + n / 2, 1 + n] {
            let error = run(n, Some(index), 0, 0).unwrap_err();
            Python::attach(|py| assert!(error.is_instance_of::<PyMemoryError>(py)));
        }
    }

    #[test]
    fn concurrent_failure_preserves_the_constructor_error_after_commit() {
        let n = OVERLAP_MIN;
        for index in [2, 2 + n / 2, 1 + n] {
            let error = run(n, Some(index), 0, 1).unwrap_err();
            Python::attach(|py| {
                assert!(error.is_instance_of::<ModelIntegrityError>(py));
                assert!(error.cause(py).unwrap().is_instance_of::<PyMemoryError>(py));
            });
        }
    }

    #[test]
    fn native_rejection_takes_precedence_over_concurrent_constructor_failure() {
        assert_eq!(run(OVERLAP_MIN, Some(2), 17, 1).unwrap(), 17);
    }
}
