//! Immutable, model-independent CSR preparation from Arrow list columns. Insertion borrows the
//! prepared buffers for the identity row order, or copies only selected rows without merging again.

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::c_int;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int32Type, UInt32Type};
use arrow_array::{Float64Array, Int32Array, UInt64Array};
use arrow_schema::DataType;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::PyChunkedArray;

use crate::model::ArrowArray;
use crate::{columns, gurobi};

/// Rust-owned, merged term buffers. Keys remain in a Polars frame in the Python wrapper.
#[pyclass(frozen, module = "polarobi._native")]
#[derive(Debug)]
pub struct GroupedTerms {
    beg: Vec<usize>,
    ind: Vec<c_int>,
    val: Vec<f64>,
    bounds: Vec<(c_int, c_int)>,
    errors: Vec<Option<Invalid>>,
}

/// A selected family of already-merged rows, borrowing the cache when no reshaping is needed.
#[derive(Debug)]
pub(crate) struct Rows<'a> {
    pub(crate) beg: Cow<'a, [usize]>,
    pub(crate) ind: Cow<'a, [c_int]>,
    pub(crate) val: Cow<'a, [f64]>,
}

/// Deferred row errors: a bad term in an unmatched group must not fail insertion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Invalid {
    Null(&'static str),
    WideIndex,
    Index(c_int),
    Group(usize),
}

impl GroupedTerms {
    pub(crate) fn of(vars: &columns::Lists<'_>, coefs: &columns::Lists<'_>) -> PyResult<Self> {
        if vars.cbeg() != coefs.cbeg() || vars.nnz() != coefs.nnz() {
            return Err(PyValueError::new_err(
                "vars and coefs must hold lists of the same lengths",
            ));
        }
        let mut indices: Box<dyn Iterator<Item = Result<c_int, Invalid>> + '_> =
            match vars.item_type() {
                DataType::Int32 => Box::new(vars.items().iter().flat_map(|a| {
                    a.as_primitive::<Int32Type>()
                        .iter()
                        .map(|v| v.ok_or(Invalid::Null("vars")))
                })),
                DataType::UInt32 => Box::new(vars.items().iter().flat_map(|a| {
                    a.as_primitive::<UInt32Type>().iter().map(|v| {
                        v.ok_or(Invalid::Null("vars"))
                            .and_then(|v| c_int::try_from(v).map_err(|_| Invalid::WideIndex))
                    })
                })),
                dtype => {
                    return Err(PyTypeError::new_err(format!(
                        "column 'vars' has type {dtype}, expected Int32 or UInt32"
                    )));
                }
            };
        if coefs.item_type() != &DataType::Float64 {
            return Err(PyTypeError::new_err(format!(
                "column 'coefs' has type {}, expected Float64",
                coefs.item_type()
            )));
        }
        let mut coefficients = coefs
            .items()
            .iter()
            .flat_map(|a| a.as_primitive::<Float64Type>().iter());
        let mut cache = Self {
            beg: Vec::with_capacity(vars.rows()),
            ind: Vec::with_capacity(vars.nnz()),
            val: Vec::with_capacity(vars.nnz()),
            bounds: Vec::with_capacity(vars.rows()),
            errors: Vec::with_capacity(vars.rows()),
        };
        let mut slots = HashMap::new();
        for (row, &start) in vars.cbeg().iter().enumerate() {
            let end = vars.cbeg().get(row + 1).copied().unwrap_or(vars.nnz());
            cache.beg.push(cache.ind.len());
            slots.clear();
            let (mut low, mut high, mut error) = (0, -1, None);
            for (index, coefficient) in indices
                .by_ref()
                .zip(coefficients.by_ref())
                .take(end - start)
            {
                let pair =
                    index.and_then(|v| coefficient.ok_or(Invalid::Null("coefs")).map(|c| (v, c)));
                match pair {
                    Ok((v, c)) => {
                        low = low.min(v);
                        high = high.max(v);
                        match slots.entry(v) {
                            Entry::Occupied(slot) => cache.val[*slot.get()] += c,
                            Entry::Vacant(slot) => {
                                slot.insert(cache.ind.len());
                                cache.ind.push(v);
                                cache.val.push(c);
                            }
                        }
                    }
                    Err(bad) => {
                        error.get_or_insert(bad);
                    }
                }
            }
            cache.bounds.push((low, high));
            cache.errors.push(error);
        }
        Ok(cache)
    }

    pub(crate) fn select(
        &self,
        groups: &[Option<usize>],
        n_vars: usize,
    ) -> Result<Rows<'_>, Invalid> {
        let (mut low, mut high) = (0, -1);
        for &group in groups.iter().flatten() {
            let &(lo, hi) = self.bounds.get(group).ok_or(Invalid::Group(group))?;
            if let Some(error) = self.errors[group] {
                return Err(error);
            }
            low = low.min(lo);
            high = high.max(hi);
        }
        if low < 0 {
            return Err(Invalid::Index(low));
        }
        if usize::try_from(high).is_ok_and(|high| high >= n_vars) {
            return Err(Invalid::Index(high));
        }
        if groups.len() == self.beg.len() && groups.iter().enumerate().all(|(i, &g)| g == Some(i)) {
            return Ok(Rows {
                beg: Cow::Borrowed(&self.beg),
                ind: Cow::Borrowed(&self.ind),
                val: Cow::Borrowed(&self.val),
            });
        }
        let mut beg = Vec::with_capacity(groups.len());
        let mut ind = Vec::new();
        let mut val = Vec::new();
        for &group in groups {
            beg.push(ind.len());
            if let Some(group) = group {
                let start = self.beg[group];
                let end = self.beg.get(group + 1).copied().unwrap_or(self.ind.len());
                ind.extend_from_slice(&self.ind[start..end]);
                val.extend_from_slice(&self.val[start..end]);
            }
        }
        Ok(Rows {
            beg: Cow::Owned(beg),
            ind: Cow::Owned(ind),
            val: Cow::Owned(val),
        })
    }
}

#[pymethods]
impl GroupedTerms {
    /// Export selected CSR buffers through Arrow for diagnostics, without touching a model.
    /// Insertion uses the buffers directly and does not call this copying diagnostic method.
    fn export(
        &self,
        py: Python<'_>,
        groups: PyChunkedArray,
        n_vars: usize,
    ) -> PyResult<(ArrowArray, ArrowArray, ArrowArray)> {
        let groups = crate::grouped::groups(&groups)?;
        let rows = self
            .select(&groups, n_vars)
            .map_err(|e| e.error(py, n_vars))?;
        Ok((
            ArrowArray::new(
                "beg",
                Arc::new(UInt64Array::from(
                    rows.beg.iter().map(|&v| v as u64).collect::<Vec<_>>(),
                )),
            ),
            ArrowArray::new("ind", Arc::new(Int32Array::from(rows.ind.into_owned()))),
            ArrowArray::new("val", Arc::new(Float64Array::from(rows.val.into_owned()))),
        ))
    }
}

impl Invalid {
    pub(crate) fn error(self, py: Python<'_>, n_vars: usize) -> PyErr {
        match self {
            Self::Null(column) => {
                PyValueError::new_err(format!("column '{column}' contains nulls"))
            }
            Self::WideIndex => {
                PyValueError::new_err("column 'vars' exceeds the Gurobi index range")
            }
            Self::Group(group) => {
                PyValueError::new_err(format!("cached group index {group} out of range"))
            }
            Self::Index(bad) => gurobi::error(
                py,
                gurobi::INDEX_OUT_OF_RANGE,
                &format!("Variable index {bad} out of range: the model has {n_vars} variables"),
            ),
        }
    }
}

/// Prepare and merge Arrow term lists once; this call does not access a model or the Gurobi API.
#[pyfunction]
pub fn prepare_sum(vars: PyChunkedArray, coefs: PyChunkedArray) -> PyResult<GroupedTerms> {
    GroupedTerms::of(
        &columns::Lists::new("vars", &vars)?,
        &columns::Lists::new("coefs", &coefs)?,
    )
}

pub(crate) fn groups(column: &PyChunkedArray) -> PyResult<Vec<Option<usize>>> {
    if column.field().data_type() != &DataType::UInt32 {
        return Err(PyTypeError::new_err(
            "cached group indices must have type UInt32",
        ));
    }
    Ok(column
        .chunks()
        .iter()
        .flat_map(|a| {
            a.as_primitive::<UInt32Type>()
                .iter()
                .map(|v| v.map(|v| v as usize))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, ArrayRef, LargeListArray};

    fn arrays(
        vars: Vec<Vec<Option<i32>>>,
        coefs: Vec<Vec<Option<f64>>>,
    ) -> (Vec<ArrayRef>, Vec<ArrayRef>) {
        (
            vec![Arc::new(LargeListArray::from_iter_primitive::<
                Int32Type,
                _,
                _,
            >(vars.into_iter().map(Some)))],
            vec![Arc::new(LargeListArray::from_iter_primitive::<
                Float64Type,
                _,
                _,
            >(coefs.into_iter().map(Some)))],
        )
    }

    fn prepare(vars: &[ArrayRef], coefs: &[ArrayRef]) -> PyResult<GroupedTerms> {
        let vars = columns::Lists::of("vars", vars[0].data_type(), vars)?;
        let coefs = columns::Lists::of("coefs", coefs[0].data_type(), coefs)?;
        GroupedTerms::of(&vars, &coefs)
    }

    #[test]
    fn merges_once_in_first_appearance_order_and_borrows_identity() {
        let (vars, coefs) = arrays(
            vec![vec![Some(2), Some(0), Some(2)], vec![Some(1)]],
            vec![vec![Some(2.0), Some(3.0), Some(4.0)], vec![Some(-0.0)]],
        );
        let cache = prepare(&vars, &coefs).unwrap();
        drop((vars, coefs)); // Prepared buffers are owned, not borrowed from temporary Arrow input.
        for _ in 0..2 {
            let rows = cache.select(&[Some(0), Some(1)], 3).unwrap();
            assert_eq!(&*rows.beg, &[0, 2]);
            assert_eq!(&*rows.ind, &[2, 0, 1]);
            assert_eq!(&rows.val[..2], &[6.0, 3.0]);
            assert_eq!(rows.val[2].to_bits(), (-0.0f64).to_bits());
            assert_eq!(rows.ind.as_ptr(), cache.ind.as_ptr());
            assert!(matches!(rows.beg, Cow::Borrowed(_)));
        }
    }

    #[test]
    fn selected_rows_repeat_reorder_and_keep_empty_rows() {
        let (vars, coefs) = arrays(
            vec![vec![Some(0)], vec![Some(1)]],
            vec![vec![Some(2.0)], vec![Some(3.0)]],
        );
        let cache = prepare(&vars, &coefs).unwrap();
        let rows = cache.select(&[Some(1), None, Some(0), Some(1)], 2).unwrap();
        assert_eq!(&*rows.beg, &[0, 1, 1, 2]);
        assert_eq!(&*rows.ind, &[1, 0, 1]);
        assert_eq!(&*rows.val, &[3.0, 2.0, 3.0]);
        assert!(matches!(rows.ind, Cow::Owned(_)));
        assert!(cache.select(&[], 0).unwrap().ind.is_empty());
        assert_eq!(cache.select(&[Some(2)], 2).unwrap_err(), Invalid::Group(2));
    }

    #[test]
    fn nulls_and_invalid_indices_are_deferred_until_selected() {
        let (vars, coefs) = arrays(
            vec![
                vec![Some(0)],
                vec![None],
                vec![Some(9)],
                vec![Some(-1)],
                vec![Some(0)],
            ],
            vec![
                vec![Some(1.0)],
                vec![Some(1.0)],
                vec![Some(1.0)],
                vec![Some(1.0)],
                vec![None],
            ],
        );
        let cache = prepare(&vars, &coefs).unwrap();
        assert_eq!(&*cache.select(&[None, Some(0)], 1).unwrap().ind, &[0]);
        assert_eq!(
            cache.select(&[Some(1)], 1).unwrap_err(),
            Invalid::Null("vars")
        );
        assert_eq!(cache.select(&[Some(2)], 1).unwrap_err(), Invalid::Index(9));
        assert_eq!(cache.select(&[Some(3)], 1).unwrap_err(), Invalid::Index(-1));
        assert_eq!(
            cache.select(&[Some(4)], 1).unwrap_err(),
            Invalid::Null("coefs")
        );
    }

    #[test]
    fn floating_point_repeats_are_summed_left_to_right() {
        let (vars, coefs) = arrays(
            vec![vec![Some(0); 3]],
            vec![vec![Some(1e16), Some(1.0), Some(-1e16)]],
        );
        let cache = prepare(&vars, &coefs).unwrap();
        assert_eq!(cache.val, [0.0]);
        assert_eq!(cache.ind, [0]); // Do not discard a zero term before Gurobi sees it.
    }

    #[test]
    fn sliced_and_multichunk_arrow_lists_are_prepared() {
        let (vars, coefs) = arrays(
            vec![vec![Some(9)], vec![Some(0), Some(0)], vec![], vec![Some(1)]],
            vec![
                vec![Some(9.0)],
                vec![Some(2.0), Some(3.0)],
                vec![],
                vec![Some(4.0)],
            ],
        );
        let vars = vec![vars[0].slice(1, 2), vars[0].slice(3, 1)];
        let coefs = vec![coefs[0].slice(1, 2), coefs[0].slice(3, 1)];
        let cache = prepare(&vars, &coefs).unwrap();
        assert_eq!(cache.beg, [0, 1, 1]);
        assert_eq!(cache.ind, [0, 1]);
        assert_eq!(cache.val, [5.0, 4.0]);
    }

    #[test]
    fn malformed_paired_lists_are_rejected() {
        let (vars, coefs) = arrays(vec![vec![], vec![Some(0)]], vec![vec![Some(1.0)], vec![]]);
        assert!(prepare(&vars, &coefs).is_err());
    }
}
