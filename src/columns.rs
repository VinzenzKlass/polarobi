//! Zero-copy views of Arrow columns as the flat arrays the Gurobi C API expects.
//!
//! A single-chunk column is borrowed in place. A multi-chunk column is concatenated once, since
//! Gurobi needs one contiguous array. Nulls are rejected: Gurobi has no notion of a missing value.

use std::borrow::Cow;
use std::ffi::{c_char, c_int};
use std::marker::PhantomData;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, OffsetSizeTrait};
use arrow_schema::DataType;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_arrow::PyChunkedArray;

/// The chunks, verified to hold no nulls and, if given, `len` values in total.
fn checked<'a>(name: &str, chunks: &'a [ArrayRef], len: Option<usize>) -> PyResult<&'a [ArrayRef]> {
    if chunks.iter().any(|c| c.null_count() > 0) {
        return Err(PyValueError::new_err(format!(
            "column '{name}' contains nulls"
        )));
    }
    let n: usize = chunks.iter().map(|c| c.len()).sum();
    if let Some(len) = len.filter(|&len| len != n) {
        return Err(PyValueError::new_err(format!(
            "column '{name}' has length {n}, expected {len}"
        )));
    }
    Ok(chunks)
}

/// The values of primitive chunks as `U`, a type with the layout of `T::Native` for which
/// `convert` is the identity on bits, so that a single chunk is borrowed in place. Several chunks
/// are concatenated, converting each value.
fn values<T, U>(chunks: &'_ [ArrayRef], convert: impl Fn(T::Native) -> U) -> Cow<'_, [U]>
where
    T: ArrowPrimitiveType,
    U: Copy,
{
    const {
        assert!(size_of::<T::Native>() == size_of::<U>());
        assert!(align_of::<T::Native>() == align_of::<U>());
    }
    match chunks {
        [one] => {
            let v = one.as_primitive::<T>().values();
            // SAFETY: `U` has the layout of `T::Native`, and the callers pair plain numbers for
            // which every bit pattern is valid (`u32`/`i32`, `u8`/`i8`, `f64`/`f64`).
            Cow::Borrowed(unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len()) })
        }
        _ => {
            let mut out = Vec::with_capacity(chunks.iter().map(|c| c.len()).sum());
            for chunk in chunks {
                out.extend(
                    chunk
                        .as_primitive::<T>()
                        .values()
                        .iter()
                        .map(|&x| convert(x)),
                );
            }
            Cow::Owned(out)
        }
    }
}

fn type_error(name: &str, dtype: &DataType, expected: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "column '{name}' has type {dtype}, expected {expected}"
    ))
}

fn dtype(col: &PyChunkedArray) -> &DataType {
    col.field().data_type()
}

pub fn f64s<'a>(
    name: &str,
    col: &'a PyChunkedArray,
    len: Option<usize>,
) -> PyResult<Cow<'a, [f64]>> {
    f64s_of(name, dtype(col), col.chunks(), len)
}

pub fn f64s_of<'a>(
    name: &str,
    dtype: &DataType,
    chunks: &'a [ArrayRef],
    len: Option<usize>,
) -> PyResult<Cow<'a, [f64]>> {
    let chunks = checked(name, chunks, len)?;
    match dtype {
        DataType::Float64 => Ok(values::<Float64Type, f64>(chunks, |x| x)),
        dt => Err(type_error(name, dt, "Float64")),
    }
}

/// Gurobi indices are C ints. UInt32 (polars' row index type) is reinterpreted in place once it
/// is known to fit.
pub fn indices<'a>(
    name: &str,
    col: &'a PyChunkedArray,
    len: Option<usize>,
) -> PyResult<Cow<'a, [c_int]>> {
    indices_of(name, dtype(col), col.chunks(), len)
}

pub fn indices_of<'a>(
    name: &str,
    dtype: &DataType,
    chunks: &'a [ArrayRef],
    len: Option<usize>,
) -> PyResult<Cow<'a, [c_int]>> {
    let chunks = checked(name, chunks, len)?;
    match dtype {
        DataType::Int32 => Ok(values::<Int32Type, c_int>(chunks, |x| x)),
        DataType::UInt32 => {
            let fits = |c: &ArrayRef| {
                c.as_primitive::<UInt32Type>()
                    .values()
                    .iter()
                    .all(|&v| v <= c_int::MAX as u32)
            };
            if !chunks.iter().all(fits) {
                return Err(PyValueError::new_err(format!(
                    "column '{name}' exceeds the Gurobi index range"
                )));
            }
            Ok(values::<UInt32Type, c_int>(chunks, |x| x as c_int))
        }
        dt => Err(type_error(name, dt, "Int32 or UInt32")),
    }
}

/// Objective indices are checked in their original Arrow dtype, before coercion can hide
/// Boolean/temporal inputs or truncate fractional floats. Standard Int32/UInt32 inputs borrow
/// their single chunk; other numeric layouts are converted once in Rust.
pub fn objective_indices<'a>(col: &'a PyChunkedArray, n_vars: usize) -> PyResult<Cow<'a, [c_int]>> {
    objective_indices_of(dtype(col), col.chunks(), n_vars)
}

fn objective_indices_of<'a>(
    dtype: &DataType,
    chunks: &'a [ArrayRef],
    n_vars: usize,
) -> PyResult<Cow<'a, [c_int]>> {
    let bad =
        || PyValueError::new_err("objective variable indices must refer to variables in the model");
    let chunks = checked("objective variable indices", chunks, None)?;
    let convert = |value: i128| {
        let index = c_int::try_from(value).map_err(|_| bad())?;
        if index < 0 || usize::try_from(index).map_err(|_| bad())? >= n_vars {
            return Err(bad());
        }
        Ok(index)
    };
    let float = |value: f64| {
        if !value.is_finite()
            || value.fract() != 0.0
            || value < 0.0
            || value > f64::from(c_int::MAX)
        {
            return Err(bad());
        }
        // The finite, whole-number value fits a C int, so this cast is exact.
        convert(i128::from(value as c_int))
    };
    macro_rules! converted {
        ($ty:ty, $convert:expr) => {{
            let mut out = Vec::with_capacity(chunks.iter().map(|c| c.len()).sum());
            for chunk in chunks {
                for &value in chunk.as_primitive::<$ty>().values() {
                    out.push($convert(value)?);
                }
            }
            Ok(Cow::Owned(out))
        }};
    }
    match dtype {
        DataType::Int32 | DataType::UInt32 => {
            let indices = indices_of("objective variable indices", dtype, chunks, None)?;
            for &index in &*indices {
                convert(i128::from(index))?;
            }
            Ok(indices)
        }
        DataType::Int8 => converted!(Int8Type, |v| convert(i128::from(v))),
        DataType::Int16 => converted!(Int16Type, |v| convert(i128::from(v))),
        DataType::Int64 => converted!(Int64Type, |v| convert(i128::from(v))),
        DataType::UInt8 => converted!(UInt8Type, |v| convert(i128::from(v))),
        DataType::UInt16 => converted!(UInt16Type, |v| convert(i128::from(v))),
        DataType::UInt64 => converted!(UInt64Type, |v| convert(i128::from(v))),
        DataType::Float32 => converted!(Float32Type, |v| float(f64::from(v))),
        DataType::Float64 => converted!(Float64Type, float),
        _ => Err(bad()),
    }
}

/// Single-byte codes such as constraint senses or variable types, as C chars.
pub fn chars<'a>(
    name: &str,
    col: &'a PyChunkedArray,
    len: Option<usize>,
) -> PyResult<Cow<'a, [c_char]>> {
    chars_of(name, dtype(col), col.chunks(), len)
}

fn chars_of<'a>(
    name: &str,
    dtype: &DataType,
    chunks: &'a [ArrayRef],
    len: Option<usize>,
) -> PyResult<Cow<'a, [c_char]>> {
    let chunks = checked(name, chunks, len)?;
    match dtype {
        DataType::UInt8 => Ok(values::<UInt8Type, c_char>(chunks, |x| x as c_char)),
        dt => Err(type_error(name, dt, "UInt8")),
    }
}

/// The names of a String column as C strings, read in place. Every name must end in its NUL
/// terminator, which the Python layer appends, so that a pointer to a name's text is a C string
/// as it stands and no name is copied.
#[derive(Debug)]
pub struct CStrings<'a> {
    /// A pointer to each name, into the buffers of the chunks borrowed for `'a`.
    ptrs: Vec<*const c_char>,
    chunks: PhantomData<&'a [ArrayRef]>,
}

impl CStrings<'_> {
    /// A pointer to each name, in the form the `char **` arguments of the Gurobi API take. The
    /// pointers are valid for as long as the column they were read from is.
    pub fn ptrs(&self) -> &[*const c_char] {
        &self.ptrs
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.ptrs.len()
    }

    #[cfg(test)]
    fn get(&self, i: usize) -> &std::ffi::CStr {
        // SAFETY: each pointer is to a NUL-terminated name inside the chunks.
        unsafe { std::ffi::CStr::from_ptr(self.ptrs[i]) }
    }
}

pub fn cstrings<'a>(
    name: &str,
    col: &'a PyChunkedArray,
    len: Option<usize>,
) -> PyResult<CStrings<'a>> {
    cstrings_of(name, col.chunks(), len)
}

pub fn cstrings_of<'a>(
    name: &str,
    chunks: &'a [ArrayRef],
    len: Option<usize>,
) -> PyResult<CStrings<'a>> {
    let chunks = checked(name, chunks, len)?;
    let mut ptrs = Vec::with_capacity(chunks.iter().map(|c| c.len()).sum());
    let mut push = |s: Option<&'a str>| -> PyResult<()> {
        let s =
            s.ok_or_else(|| PyValueError::new_err(format!("column '{name}' contains nulls")))?;
        // The terminator must be the only NUL: C reads a name up to its first.
        let Some((&0, text)) = s.as_bytes().split_last() else {
            return Err(PyValueError::new_err(format!(
                "column '{name}' holds a name without its NUL terminator"
            )));
        };
        if text.contains(&0) {
            return Err(PyValueError::new_err(format!(
                "column '{name}' contains a NUL byte"
            )));
        }
        // A string view of up to twelve bytes holds its text in the view itself, a longer one
        // and the other layouts in a data buffer: either way in memory the chunk keeps alive.
        ptrs.push(s.as_ptr().cast());
        Ok(())
    };
    for chunk in chunks {
        match chunk.data_type() {
            DataType::Utf8View => chunk.as_string_view().iter().try_for_each(&mut push)?,
            DataType::Utf8 => chunk.as_string::<i32>().iter().try_for_each(&mut push)?,
            DataType::LargeUtf8 => chunk.as_string::<i64>().iter().try_for_each(&mut push)?,
            dt => return Err(type_error(name, dt, "String")),
        }
    }
    Ok(CStrings {
        ptrs,
        chunks: PhantomData,
    })
}

/// A List column read as compressed sparse rows: row `i` holds the items at
/// `cbeg[i]..cbeg[i + 1]` of the flat item array, which is how Arrow stores lists already. A
/// single chunk whose offsets start at item 0 is borrowed as it is; otherwise the offsets are
/// rebased onto the concatenated items.
pub struct Lists<'a> {
    name: &'a str,
    item: &'a DataType,
    cbeg: Cow<'a, [usize]>,
    nnz: usize,
    items: Vec<ArrayRef>,
}

impl<'a> Lists<'a> {
    pub fn new(name: &'a str, col: &'a PyChunkedArray) -> PyResult<Self> {
        Self::of(name, dtype(col), col.chunks())
    }

    fn of(name: &'a str, dtype: &'a DataType, chunks: &'a [ArrayRef]) -> PyResult<Self> {
        let chunks = checked(name, chunks, None)?;
        match dtype {
            DataType::LargeList(field) => Self::read::<i64>(name, field.data_type(), chunks),
            DataType::List(field) => Self::read::<i32>(name, field.data_type(), chunks),
            dt => Err(type_error(name, dt, "List")),
        }
    }

    fn read<O: OffsetSizeTrait>(
        name: &'a str,
        item: &'a DataType,
        chunks: &'a [ArrayRef],
    ) -> PyResult<Self> {
        const { assert!(size_of::<usize>() == size_of::<i64>()) };
        let bad = || PyValueError::new_err(format!("column '{name}' has invalid list offsets"));
        if let [one] = chunks
            && O::IS_LARGE
        {
            let list = one.as_list::<O>();
            let offsets = list.value_offsets();
            let (first, last) = (offsets[0].as_usize(), offsets[offsets.len() - 1].as_usize());
            if first == 0 {
                let rows = offsets.len() - 1;
                // SAFETY: the offsets are `i64` (asserted above) and non-negative by Arrow's
                // invariant, so they reinterpret as `usize`.
                let cbeg = unsafe { std::slice::from_raw_parts(offsets.as_ptr().cast(), rows) };
                return Ok(Self {
                    name,
                    item,
                    cbeg: Cow::Borrowed(cbeg),
                    nnz: last,
                    items: vec![list.values().slice(0, last)],
                });
            }
        }
        let rows = chunks.iter().map(|c| c.len()).sum();
        let (mut cbeg, mut nnz, mut items) = (Vec::with_capacity(rows), 0, Vec::new());
        for chunk in chunks {
            let list = chunk.as_list::<O>();
            let offsets = list.value_offsets();
            let (first, last) = (offsets[0].as_usize(), offsets[offsets.len() - 1].as_usize());
            for &offset in &offsets[..offsets.len() - 1] {
                cbeg.push(nnz + offset.as_usize().checked_sub(first).ok_or_else(bad)?);
            }
            let len = last.checked_sub(first).ok_or_else(bad)?;
            items.push(list.values().slice(first, len));
            nnz += len;
        }
        Ok(Self {
            name,
            item,
            cbeg: Cow::Owned(cbeg),
            nnz,
            items,
        })
    }

    /// The start of every row in the items; `nnz()` ends the last.
    pub fn cbeg(&self) -> &[usize] {
        &self.cbeg
    }

    pub fn rows(&self) -> usize {
        self.cbeg.len()
    }

    pub fn nnz(&self) -> usize {
        self.nnz
    }

    pub fn indices(&self) -> PyResult<Cow<'_, [c_int]>> {
        indices_of(self.name, self.item, &self.items, Some(self.nnz))
    }

    pub fn f64s(&self) -> PyResult<Cow<'_, [f64]>> {
        f64s_of(self.name, self.item, &self.items, Some(self.nnz))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::types::Int64Type;
    use arrow_array::{
        Float64Array, Int32Array, Int64Array, LargeListArray, LargeStringArray, ListArray,
        StringArray, StringViewArray, UInt8Array, UInt32Array,
    };

    use super::*;

    /// The error as Python shows it, e.g. "ValueError: column 'x' contains nulls".
    fn message(err: PyErr) -> String {
        Python::initialize();
        err.to_string()
    }

    fn arrays(chunks: impl IntoIterator<Item = impl Array + 'static>) -> Vec<ArrayRef> {
        chunks
            .into_iter()
            .map(|c| Arc::new(c) as ArrayRef)
            .collect()
    }

    #[test]
    fn objective_accepts_narrow_indices_against_wide_models() {
        let chunks = arrays([UInt8Array::from(vec![0, 255])]);
        assert_eq!(
            &*objective_indices_of(&DataType::UInt8, &chunks, 300).unwrap(),
            &[0, 255]
        );
        let chunks = arrays([arrow_array::UInt16Array::from(vec![0, 65_535])]);
        assert_eq!(
            &*objective_indices_of(&DataType::UInt16, &chunks, 70_000).unwrap(),
            &[0, 65_535]
        );
        let chunks = arrays([Int64Array::from(vec![0, 50_000])]);
        assert_eq!(
            &*objective_indices_of(&DataType::Int64, &chunks, 50_001).unwrap(),
            &[0, 50_000]
        );
    }

    #[test]
    fn objective_borrows_standard_indices_and_handles_chunks_and_slices() {
        let chunks = arrays([UInt32Array::from(vec![0, 2])]);
        let indices = objective_indices_of(&DataType::UInt32, &chunks, 3).unwrap();
        assert!(matches!(indices, Cow::Borrowed(_)));
        let chunks = arrays([Int32Array::from(vec![1, 0, 2]).slice(1, 2)]);
        assert_eq!(
            &*objective_indices_of(&DataType::Int32, &chunks, 3).unwrap(),
            &[0, 2]
        );
        let chunks = arrays([Float64Array::from(vec![0.0]), Float64Array::from(vec![2.0])]);
        assert_eq!(
            &*objective_indices_of(&DataType::Float64, &chunks, 3).unwrap(),
            &[0, 2]
        );
    }

    #[test]
    fn objective_rejects_fractional_nonfinite_and_out_of_range_indices() {
        for bad in [-0.5, 0.9, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 3.0] {
            let chunks = arrays([Float64Array::from(vec![0.0, bad])]);
            assert!(objective_indices_of(&DataType::Float64, &chunks, 3).is_err());
        }
        let chunks = arrays([arrow_array::UInt64Array::from(vec![u64::MAX])]);
        assert!(objective_indices_of(&DataType::UInt64, &chunks, 3).is_err());
        let chunks = arrays([UInt32Array::from(vec![u32::MAX])]);
        assert!(objective_indices_of(&DataType::UInt32, &chunks, 3).is_err());
        let chunks = arrays([Int32Array::from(vec![-1])]);
        assert!(objective_indices_of(&DataType::Int32, &chunks, 3).is_err());
        let chunks = arrays([Int32Array::from(vec![0])]);
        assert!(objective_indices_of(&DataType::Int32, &chunks, 0).is_err());
    }

    #[test]
    fn objective_rejects_original_nonnumeric_dtypes_and_nulls() {
        let chunks = arrays([arrow_array::BooleanArray::from(vec![false])]);
        assert!(objective_indices_of(&DataType::Boolean, &chunks, 3).is_err());
        let chunks = arrays([arrow_array::Date32Array::from(vec![0])]);
        assert!(objective_indices_of(&DataType::Date32, &chunks, 3).is_err());
        let chunks = arrays([Int32Array::from(vec![Some(0), None])]);
        assert!(objective_indices_of(&DataType::Int32, &chunks, 3).is_err());
    }

    #[test]
    fn single_chunk_is_borrowed_in_place() {
        let chunks = arrays([Int32Array::from(vec![3, 1, 2])]);
        let got = indices_of("i", &DataType::Int32, &chunks, Some(3)).unwrap();
        assert!(matches!(got, Cow::Borrowed(_)));
        assert_eq!(&*got, &[3, 1, 2]);
        let chunks = arrays([UInt32Array::from(vec![0, c_int::MAX as u32])]);
        let got = indices_of("i", &DataType::UInt32, &chunks, None).unwrap();
        assert!(matches!(got, Cow::Borrowed(_)));
        assert_eq!(&*got, &[0, c_int::MAX]);
    }

    #[test]
    fn chunks_are_concatenated() {
        let chunks = arrays([
            UInt32Array::from(vec![1, 2]),
            UInt32Array::from(Vec::<u32>::new()),
            UInt32Array::from(vec![3]),
        ]);
        let got = indices_of("i", &DataType::UInt32, &chunks, Some(3)).unwrap();
        assert!(matches!(got, Cow::Owned(_)));
        assert_eq!(&*got, &[1, 2, 3]);
        let chunks = arrays([
            Float64Array::from(vec![-0.0]),
            Float64Array::from(vec![f64::INFINITY, 1.5]),
        ]);
        let got = f64s_of("f", &DataType::Float64, &chunks, Some(3)).unwrap();
        assert_eq!(got[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(&got[1..], &[f64::INFINITY, 1.5]);
        let (lt, eq) = (60u8, 61u8);
        let chunks = arrays([UInt8Array::from(vec![lt]), UInt8Array::from(vec![eq, 255])]);
        let got = chars_of("c", &DataType::UInt8, &chunks, Some(3)).unwrap();
        assert_eq!(&*got, &[lt as c_char, eq as c_char, 255u8 as c_char]);
        assert!(
            f64s_of("f", &DataType::Float64, &[], Some(0))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn indices_beyond_c_int_are_rejected() {
        // In a later chunk too, where the values are copied rather than borrowed.
        let chunks = arrays([
            UInt32Array::from(vec![0]),
            UInt32Array::from(vec![c_int::MAX as u32 + 1]),
        ]);
        let err = indices_of("ind", &DataType::UInt32, &chunks, None).unwrap_err();
        assert_eq!(
            message(err),
            "ValueError: column 'ind' exceeds the Gurobi index range"
        );
    }

    #[test]
    fn nulls_lengths_and_types_are_checked() {
        let chunks = arrays([Float64Array::from(vec![Some(1.0), None])]);
        let err = f64s_of("lb", &DataType::Float64, &chunks, None).unwrap_err();
        assert_eq!(message(err), "ValueError: column 'lb' contains nulls");
        let chunks = arrays([Float64Array::from(vec![1.0, 2.0])]);
        let err = f64s_of("lb", &DataType::Float64, &chunks, Some(3)).unwrap_err();
        assert_eq!(
            message(err),
            "ValueError: column 'lb' has length 2, expected 3"
        );
        let chunks = arrays([Int64Array::from(vec![1])]);
        let err = indices_of("ind", &DataType::Int64, &chunks, None).unwrap_err();
        assert_eq!(
            message(err),
            "TypeError: column 'ind' has type Int64, expected Int32 or UInt32"
        );
        let err = f64s_of("lb", &DataType::Int64, &chunks, None).unwrap_err();
        assert_eq!(
            message(err),
            "TypeError: column 'lb' has type Int64, expected Float64"
        );
        let err = chars_of("vtype", &DataType::Int64, &chunks, None).unwrap_err();
        assert_eq!(
            message(err),
            "TypeError: column 'vtype' has type Int64, expected UInt8"
        );
    }

    #[test]
    fn strings_of_every_layout() {
        let long = "a name longer than twelve bytes\0"; // not inlined in a string view
        let chunks: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec!["x[1]\0", "\0"])),
            Arc::new(LargeStringArray::from(vec!["\u{fc}\0"])),
            Arc::new(StringViewArray::from(vec![long, "inlined\0"])),
        ];
        let got = cstrings_of("names", &chunks, Some(5)).unwrap();
        let strs: Vec<&str> = (0..got.len())
            .map(|i| got.get(i).to_str().unwrap())
            .collect();
        let long = long.trim_end_matches('\0');
        assert_eq!(strs, ["x[1]", "", "\u{fc}", long, "inlined"]);
    }

    #[test]
    fn names_are_read_in_place() {
        let long = "a name longer than twelve bytes\0";
        let chunks = arrays([StringViewArray::from(vec![long, "inlined\0"])]);
        let got = cstrings_of("names", &chunks, Some(2)).unwrap();
        let view = chunks[0].as_string_view();
        let ptrs = got.ptrs();
        assert_eq!(ptrs[0], view.value(0).as_ptr().cast());
        assert_eq!(ptrs[1], view.value(1).as_ptr().cast());
        // The short name lies in the views themselves, the long one in a data buffer.
        let views = view.views().as_ptr_range();
        let within = |p: *const c_char| views.contains(&p.cast());
        assert!(!within(ptrs[0]));
        assert!(within(ptrs[1]));
        let chunks = arrays([StringArray::from(vec!["a\0", "bc\0"])]);
        let got = cstrings_of("names", &chunks, Some(2)).unwrap();
        let values = chunks[0].as_string::<i32>().value_data().as_ptr();
        assert_eq!(got.ptrs(), [values.cast(), values.wrapping_add(2).cast()]);
    }

    #[test]
    fn empty_names_are_their_terminators() {
        let chunks = arrays([StringArray::from(vec!["\0", "\0", "\0"])]);
        let got = cstrings_of("names", &chunks, Some(3)).unwrap();
        assert_eq!(got.ptrs().len(), 3);
        assert!((0..3).all(|i| got.get(i).is_empty()));
    }

    #[test]
    fn sliced_names_are_read_from_the_slice() {
        let long = "a name longer than twelve bytes, held in a data buffer\0";
        let mut parent: Vec<&str> = std::iter::repeat_n(long, 1000).collect();
        parent[11] = "short\0";
        let want = [long.trim_end_matches('\0'), "short"];
        for chunks in [
            arrays([StringViewArray::from(parent.clone()).slice(10, 2)]),
            arrays([StringArray::from(parent.clone()).slice(10, 2)]),
        ] {
            let got = cstrings_of("names", &chunks, Some(2)).unwrap();
            let strs: Vec<&str> = (0..2).map(|i| got.get(i).to_str().unwrap()).collect();
            assert_eq!(strs, want);
        }
    }

    #[test]
    fn bad_strings_are_rejected() {
        for bad in ["a\0b\0", "a\0\0", "\0\0"] {
            for chunks in [
                arrays([StringArray::from(vec![bad])]),
                arrays([StringViewArray::from(vec![bad])]),
            ] {
                let err = cstrings_of("names", &chunks, None).unwrap_err();
                assert_eq!(
                    message(err),
                    "ValueError: column 'names' contains a NUL byte"
                );
            }
        }
        for bad in ["a", "", "a\0b"] {
            let chunks = arrays([StringArray::from(vec!["ok\0", bad])]);
            let err = cstrings_of("names", &chunks, None).unwrap_err();
            assert_eq!(
                message(err),
                "ValueError: column 'names' holds a name without its NUL terminator"
            );
        }
        let chunks = arrays([StringArray::from(vec![Some("a\0"), None])]);
        let err = cstrings_of("names", &chunks, None).unwrap_err();
        assert_eq!(message(err), "ValueError: column 'names' contains nulls");
        let chunks = arrays([Int32Array::from(vec![1])]);
        let err = cstrings_of("names", &chunks, None).unwrap_err();
        assert_eq!(
            message(err),
            "TypeError: column 'names' has type Int32, expected String"
        );
        let chunks = arrays([StringArray::from(vec!["a\0"])]);
        let err = cstrings_of("names", &chunks, Some(2)).unwrap_err();
        assert_eq!(
            message(err),
            "ValueError: column 'names' has length 1, expected 2"
        );
    }

    type Rows = Vec<Option<Vec<Option<u32>>>>;

    fn rows(rows: &[&[u32]]) -> Rows {
        rows.iter()
            .map(|r| Some(r.iter().copied().map(Some).collect()))
            .collect()
    }

    fn large(r: Rows) -> LargeListArray {
        LargeListArray::from_iter_primitive::<UInt32Type, _, _>(r)
    }

    fn small(r: Rows) -> ListArray {
        ListArray::from_iter_primitive::<UInt32Type, _, _>(r)
    }

    fn read(chunks: &[ArrayRef]) -> PyResult<Lists<'_>> {
        Lists::of("vars", chunks[0].data_type(), chunks)
    }

    /// The lists as the CSR they read as: row starts, item count and items.
    fn csr(lists: &Lists<'_>) -> (Vec<usize>, usize, Vec<c_int>) {
        let items = lists.indices().unwrap().into_owned();
        (lists.cbeg().to_vec(), lists.nnz(), items)
    }

    #[test]
    fn large_list_from_zero_is_borrowed() {
        let chunks = arrays([large(rows(&[&[0, 1], &[], &[2]]))]);
        let lists = read(&chunks).unwrap();
        assert!(matches!(lists.cbeg, Cow::Borrowed(_)));
        assert_eq!(lists.rows(), 3);
        assert_eq!(csr(&lists), (vec![0, 2, 2], 3, vec![0, 1, 2]));
    }

    #[test]
    fn sliced_lists_are_rebased() {
        let chunks = arrays([large(rows(&[&[9, 9], &[1], &[2, 3], &[9]])).slice(1, 2)]);
        let lists = read(&chunks).unwrap();
        assert!(matches!(lists.cbeg, Cow::Owned(_)));
        assert_eq!(csr(&lists), (vec![0, 1], 3, vec![1, 2, 3]));
    }

    #[test]
    fn small_offsets_are_widened() {
        let chunks = arrays([small(rows(&[&[4], &[5, 6]]))]);
        assert_eq!(csr(&read(&chunks).unwrap()), (vec![0, 1], 3, vec![4, 5, 6]));
        let chunks = arrays([small(rows(&[&[7], &[8, 9], &[]])).slice(1, 2)]);
        assert_eq!(csr(&read(&chunks).unwrap()), (vec![0, 2], 2, vec![8, 9]));
    }

    #[test]
    fn chunks_of_lists_are_joined() {
        let chunks = arrays([
            large(rows(&[&[0]])),
            large(rows(&[])),
            large(rows(&[&[9], &[1, 2], &[]])).slice(1, 2),
            large(rows(&[&[], &[3]])),
        ]);
        let lists = read(&chunks).unwrap();
        assert_eq!(lists.rows(), 5);
        assert_eq!(csr(&lists), (vec![0, 1, 3, 3, 3], 4, vec![0, 1, 2, 3]));
    }

    #[test]
    fn list_items_convert_like_columns() {
        let r: Vec<Option<Vec<Option<f64>>>> = vec![Some(vec![Some(1.5)]), Some(vec![Some(-2.0)])];
        let chunks = arrays([LargeListArray::from_iter_primitive::<Float64Type, _, _>(r)]);
        assert_eq!(&*read(&chunks).unwrap().f64s().unwrap(), &[1.5, -2.0]);
        let err = read(&chunks).unwrap().indices().unwrap_err();
        assert_eq!(
            message(err),
            "TypeError: column 'vars' has type Float64, expected Int32 or UInt32"
        );
        let r: Vec<Option<Vec<Option<i64>>>> = vec![Some(vec![Some(1)])];
        let chunks = arrays([LargeListArray::from_iter_primitive::<Int64Type, _, _>(r)]);
        let err = read(&chunks).unwrap().f64s().unwrap_err();
        assert_eq!(
            message(err),
            "TypeError: column 'vars' has type Int64, expected Float64"
        );
    }

    #[test]
    fn null_lists_and_items_are_rejected() {
        let chunks = arrays([large(vec![Some(vec![Some(0)]), None])]);
        let err = read(&chunks).err().unwrap();
        assert_eq!(message(err), "ValueError: column 'vars' contains nulls");
        let chunks = arrays([large(vec![Some(vec![Some(0), None])])]);
        let err = read(&chunks).unwrap().indices().unwrap_err();
        assert_eq!(message(err), "ValueError: column 'vars' contains nulls");
    }

    #[test]
    fn non_lists_are_rejected() {
        let chunks = arrays([UInt32Array::from(vec![0])]);
        let err = read(&chunks).err().unwrap();
        assert_eq!(
            message(err),
            "TypeError: column 'vars' has type UInt32, expected List"
        );
    }
}
