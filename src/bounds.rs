//! Expand lower/upper rows and activation terms in bulk from Arrow, then add them in one C call.

use std::borrow::Cow;
use std::ffi::{CStr, c_char, c_int};
use std::ptr;
use std::sync::Arc;

use arrow_array::{
    Float64Array, Int32Array, LargeStringArray, UInt8Array, UInt32Array, UInt64Array,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3_arrow::PyChunkedArray;

use crate::columns;
use crate::gurobi::{self, api};
use crate::handles::{GurobiCall, with_handles};
use crate::model::{ArrowArray, Csr, Invalid, c_int_len, merge_repeats, model_ptr, validate};

const INFINITY: f64 = 1e100;

/// Owned sparse rows. Preparing them is model-free; adding them is a separate atomic C call.
#[pyclass(frozen, module = "polarobi._native")]
pub struct PreparedBounds {
    csr: Csr,
    sense: Vec<c_char>,
    rhs: Vec<f64>,
    rows: Vec<u32>,
    side: Vec<u8>,
    width: usize,
    names: Option<arrow_array::ArrayRef>,
}

#[pymethods]
impl PreparedBounds {
    #[getter]
    fn rows(&self) -> ArrowArray {
        ArrowArray::new("rows", Arc::new(UInt32Array::from(self.rows.clone())))
    }

    #[getter]
    fn side(&self) -> ArrowArray {
        ArrowArray::new("side", Arc::new(UInt8Array::from(self.side.clone())))
    }

    #[getter]
    fn offsets(&self) -> ArrowArray {
        ArrowArray::new(
            "offsets",
            Arc::new(UInt64Array::from_iter_values(
                self.csr.0.iter().map(|&v| v as u64),
            )),
        )
    }

    #[getter]
    fn indices(&self) -> ArrowArray {
        ArrowArray::new("indices", Arc::new(Int32Array::from(self.csr.1.clone())))
    }

    #[getter]
    fn coefficients(&self) -> ArrowArray {
        ArrowArray::new(
            "coefficients",
            Arc::new(Float64Array::from(self.csr.2.clone())),
        )
    }

    #[getter]
    fn senses(&self) -> ArrowArray {
        ArrowArray::new(
            "senses",
            Arc::new(UInt8Array::from_iter_values(
                self.sense.iter().map(|&v| v as u8),
            )),
        )
    }

    #[getter]
    fn rhs(&self) -> ArrowArray {
        ArrowArray::new("rhs", Arc::new(Float64Array::from(self.rhs.clone())))
    }

    #[getter]
    fn names(&self) -> Option<ArrowArray> {
        self.names
            .as_ref()
            .map(|names| ArrowArray::new("names", names.clone()))
    }
}

/// Read Arrow lists and optional bounds/activation columns, without touching a model.
#[pyfunction]
#[pyo3(signature = (vars, coefs, n_vars, lb=None, ub=None, active=None, lb_names=None, ub_names=None))]
#[allow(clippy::too_many_arguments)]
pub fn prepare_bounds(
    py: Python<'_>,
    vars: PyChunkedArray,
    coefs: PyChunkedArray,
    n_vars: usize,
    lb: Option<PyChunkedArray>,
    ub: Option<PyChunkedArray>,
    active: Option<PyChunkedArray>,
    lb_names: Option<PyChunkedArray>,
    ub_names: Option<PyChunkedArray>,
) -> PyResult<PreparedBounds> {
    let vars = columns::Lists::new("vars", &vars)?;
    let coefs = columns::Lists::new("coefs", &coefs)?;
    if vars.cbeg() != coefs.cbeg() || vars.nnz() != coefs.nnz() {
        return Err(PyValueError::new_err(
            "vars and coefs must hold lists of the same lengths",
        ));
    }
    let n = vars.rows();
    c_int_len("bound rows", n)?;
    let cind = vars.indices()?;
    let cval = coefs.f64s()?;
    let lb = lb
        .as_ref()
        .map(|c| columns::f64s("lb", c, Some(n)))
        .transpose()?;
    let ub = ub
        .as_ref()
        .map(|c| columns::f64s("ub", c, Some(n)))
        .transpose()?;
    let active = active
        .as_ref()
        .map(|c| columns::indices("active", c, Some(n)))
        .transpose()?;
    let mut prepared = expand(
        vars.cbeg(),
        &cind,
        &cval,
        n_vars,
        lb.as_deref(),
        ub.as_deref(),
        active.as_deref(),
    )
    .map_err(|err| match err {
        InvalidBounds::Index(bad) => gurobi::error(
            py,
            gurobi::INDEX_OUT_OF_RANGE,
            &format!("Variable index {bad} out of range: the model has {n_vars} variables"),
        ),
        other => PyValueError::new_err(other.message()),
    })?;
    let lb_names = lb_names
        .as_ref()
        .map(|c| columns::cstrings("lb_names", c, Some(n)))
        .transpose()?;
    let ub_names = ub_names
        .as_ref()
        .map(|c| columns::cstrings("ub_names", c, Some(n)))
        .transpose()?;
    if lb_names.is_some() || ub_names.is_some() {
        let names = prepared
            .rows
            .iter()
            .zip(&prepared.side)
            .map(|(&row, &side)| {
                let names = if side == 0 { &lb_names } else { &ub_names };
                let Some(names) = names else {
                    return Ok("\0");
                };
                // SAFETY: cstrings verified NUL termination; the borrowed Arrow buffers outlive this builder.
                let bytes =
                    unsafe { CStr::from_ptr(names.ptrs()[row as usize]) }.to_bytes_with_nul();
                std::str::from_utf8(bytes).map_err(|err| PyValueError::new_err(err.to_string()))
            })
            .collect::<PyResult<Vec<_>>>()?;
        prepared.names = Some(Arc::new(LargeStringArray::from_iter_values(names)));
    }
    Ok(prepared)
}

/// Add all prepared rows through GRBXaddconstrs, registering their gurobipy handles in bulk.
#[pyfunction]
#[pyo3(signature = (cmodel, bounds, pool=None, cls=None))]
pub fn add_bounds(
    cmodel: &Bound<'_, PyAny>,
    bounds: &PreparedBounds,
    pool: Option<&Bound<'_, PyList>>,
    cls: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let (api, model) = (api()?, model_ptr(cmodel)?);
    let n = bounds.rows.len();
    let count = c_int_len("constraints", n)?;
    let names = bounds
        .names
        .as_ref()
        .map(|names| columns::cstrings_of("names", std::slice::from_ref(names), Some(n)))
        .transpose()?;
    let names = names.as_ref().map(columns::CStrings::ptrs);
    let (cbeg, cind, cval) = &bounds.csr;
    let call = || {
        let (cbeg, cind, cval) = match merge_repeats(cbeg, cind, cval, bounds.width) {
            Some((beg, ind, val)) => (Cow::Owned(beg), Cow::Owned(ind), Cow::Owned(val)),
            None => (
                Cow::Borrowed(&**cbeg),
                Cow::Borrowed(&**cind),
                Cow::Borrowed(&**cval),
            ),
        };
        // SAFETY: expand validated offsets/indices and lengths; all buffers and model outlive the call.
        unsafe {
            (api.xaddconstrs)(
                model,
                count,
                cind.len(),
                cbeg.as_ptr(),
                cind.as_ptr(),
                cval.as_ptr(),
                bounds.sense.as_ptr(),
                bounds.rhs.as_ptr(),
                names.map_or(ptr::null(), <[_]>::as_ptr),
            )
        }
    };
    // SAFETY: the closure only borrows model and Rust/Arrow buffers, touches no Python, and is not shared.
    let call = unsafe { GurobiCall::new(call) };
    let rc = with_handles(cmodel, pool.zip(cls), n, call)?;
    api.check(cmodel.py(), model, rc)
}

#[derive(Debug, PartialEq)]
enum InvalidBounds {
    Shape,
    Index(c_int),
    NaN,
    TooLarge,
}

impl InvalidBounds {
    fn message(&self) -> &'static str {
        match self {
            Self::Shape => {
                "bounds, activation and term columns must have matching lengths and valid offsets"
            }
            Self::Index(_) => "activation or term index out of range",
            Self::NaN => "bounds must not contain NaN",
            Self::TooLarge => "too many bounded rows or terms for one call",
        }
    }
}

/// Expand validated CSR rows; each original row keeps its own activation index.
#[allow(clippy::too_many_arguments)]
fn expand(
    cbeg: &[usize],
    cind: &[c_int],
    cval: &[f64],
    n_vars: usize,
    lb: Option<&[f64]>,
    ub: Option<&[f64]>,
    active: Option<&[c_int]>,
) -> Result<PreparedBounds, InvalidBounds> {
    let n = cbeg.len();
    if cval.len() != cind.len()
        || (lb.is_none() && ub.is_none())
        || lb.is_some_and(|v| v.len() != n)
        || ub.is_some_and(|v| v.len() != n)
        || active.is_some_and(|v| v.len() != n)
        || (n == 0 && !cind.is_empty())
        || cbeg.first().is_some_and(|&v| v != 0)
    {
        return Err(InvalidBounds::Shape);
    }
    let map_invalid = |err| match err {
        Invalid::Offsets => InvalidBounds::Shape,
        Invalid::Index(v) => InvalidBounds::Index(v),
    };
    let mut width = validate(cbeg, cind, n_vars).map_err(map_invalid)?;
    if let Some(active) = active {
        width = width.max(validate(&[], active, n_vars).map_err(map_invalid)?);
    }
    let capacity = n.checked_mul(2).ok_or(InvalidBounds::TooLarge)?;
    let (mut rows, mut side) = (Vec::with_capacity(capacity), Vec::with_capacity(capacity));
    for (which, bounds) in [(0, lb), (1, ub)] {
        if let Some(bounds) = bounds {
            for (row, &bound) in bounds.iter().enumerate() {
                if bound.is_nan() {
                    return Err(InvalidBounds::NaN);
                }
                if (which == 0 && bound <= -INFINITY) || (which == 1 && bound >= INFINITY) {
                    continue;
                }
                rows.push(u32::try_from(row).map_err(|_| InvalidBounds::TooLarge)?);
                side.push(which);
            }
        }
    }
    c_int::try_from(rows.len()).map_err(|_| InvalidBounds::TooLarge)?;
    let end = |row: usize| cbeg.get(row + 1).copied().unwrap_or(cind.len());
    let nnz = rows.iter().try_fold(0usize, |total, &row| {
        let row = row as usize;
        total
            .checked_add(end(row) - cbeg[row])
            .and_then(|v| v.checked_add(usize::from(active.is_some())))
            .ok_or(InvalidBounds::TooLarge)
    })?;
    let mut out = PreparedBounds {
        csr: (
            Vec::with_capacity(rows.len()),
            Vec::with_capacity(nnz),
            Vec::with_capacity(nnz),
        ),
        sense: Vec::with_capacity(rows.len()),
        rhs: Vec::with_capacity(rows.len()),
        rows,
        side,
        width,
        names: None,
    };
    for (&row, &which) in out.rows.iter().zip(&out.side) {
        let row = row as usize;
        let bounds = if which == 0 { lb } else { ub }.ok_or(InvalidBounds::Shape)?;
        let bound = bounds[row];
        out.csr.0.push(out.csr.1.len());
        out.csr.1.extend_from_slice(&cind[cbeg[row]..end(row)]);
        out.csr.2.extend_from_slice(&cval[cbeg[row]..end(row)]);
        out.sense
            .push(if which == 0 { b'>' } else { b'<' } as c_char);
        if let Some(active) = active {
            out.csr.1.push(active[row]);
            out.csr.2.push(-bound);
            out.rhs.push(0.0);
        } else {
            out.rhs.push(if bound == 0.0 { 0.0 } else { bound });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_rows_keep_distinct_activation_and_sides() {
        let out = expand(
            &[0, 2, 4],
            &[0, 1, 0, 1, 2],
            &[2.0, 3.0, 2.0, 3.0, 4.0],
            6,
            Some(&[5.0, 7.0, 6.0]),
            Some(&[8.0, 10.0, 9.0]),
            Some(&[3, 5, 4]),
        )
        .unwrap();
        assert_eq!(out.rows, [0, 1, 2, 0, 1, 2]);
        assert_eq!(out.side, [0, 0, 0, 1, 1, 1]);
        assert_eq!(out.csr.0, [0, 3, 6, 8, 11, 14]);
        assert_eq!(out.csr.1, [0, 1, 3, 0, 1, 5, 2, 4, 0, 1, 3, 0, 1, 5, 2, 4]);
        assert_eq!(
            out.csr.2,
            [
                2.0, 3.0, -5.0, 2.0, 3.0, -7.0, 4.0, -6.0, 2.0, 3.0, -8.0, 2.0, 3.0, -10.0, 4.0,
                -9.0
            ]
        );
        assert_eq!(out.rhs, [0.0; 6]);
    }

    #[test]
    fn one_sided_infinite_and_empty_rows() {
        let out = expand(
            &[0, 0],
            &[1],
            &[2.0],
            2,
            None,
            Some(&[f64::INFINITY, -0.0]),
            None,
        )
        .unwrap();
        assert_eq!(out.rows, [1]);
        assert_eq!(out.csr, (vec![0], vec![1], vec![2.0]));
        assert_eq!(out.rhs[0].to_bits(), 0.0f64.to_bits());
        let out = expand(&[], &[], &[], 0, Some(&[]), None, None).unwrap();
        assert!(out.rows.is_empty());
        let out = expand(&[0], &[], &[], 1, Some(&[2.0]), None, Some(&[0])).unwrap();
        assert_eq!(out.csr, (vec![0], vec![0], vec![-2.0]));
    }

    #[test]
    fn activation_repeated_in_expression_is_merged_in_term_order() {
        let out = expand(
            &[0],
            &[0, 1, 0],
            &[2.0, 3.0, 4.0],
            2,
            Some(&[5.0]),
            Some(&[6.0]),
            Some(&[0]),
        )
        .unwrap();
        assert_eq!(
            merge_repeats(&out.csr.0, &out.csr.1, &out.csr.2, out.width),
            Some((vec![0, 2], vec![0, 1, 0, 1], vec![1.0, 3.0, 0.0, 3.0]))
        );
    }

    #[test]
    fn invalid_shapes_bounds_and_indices_are_errors() {
        assert!(matches!(
            expand(&[0], &[0], &[], 1, Some(&[1.0]), None, None),
            Err(InvalidBounds::Shape)
        ));
        assert!(matches!(
            expand(&[0], &[0], &[1.0], 1, Some(&[f64::NAN]), None, None),
            Err(InvalidBounds::NaN)
        ));
        assert!(matches!(
            expand(&[0], &[0], &[1.0], 1, Some(&[1.0]), None, Some(&[1])),
            Err(InvalidBounds::Index(1))
        ));
        assert!(matches!(
            expand(&[1], &[0], &[1.0], 1, Some(&[1.0]), None, None),
            Err(InvalidBounds::Shape)
        ));
    }

    #[test]
    fn maximum_activation_index_is_rejected_before_expansion() {
        assert!(matches!(
            expand(
                &[0],
                &[0],
                &[1.0],
                6,
                Some(&[1.0]),
                None,
                Some(&[c_int::MAX])
            ),
            Err(InvalidBounds::Index(c_int::MAX))
        ));
    }

    #[test]
    fn maximum_term_index_is_rejected_before_expansion() {
        assert!(matches!(
            expand(
                &[0],
                &[c_int::MAX],
                &[1.0],
                6,
                None,
                Some(&[1.0]),
                Some(&[0])
            ),
            Err(InvalidBounds::Index(c_int::MAX))
        ));
    }
}
