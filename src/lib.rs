// `columns` and `model` are public for the benchmarks in `benches/` only, so hidden from docs.
#[doc(hidden)]
pub mod columns;
mod grouped;
mod gurobi;
mod handles;
#[doc(hidden)]
pub mod model;

use pyo3::prelude::*;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<model::ArrowArray>()?;
    m.add_class::<grouped::GroupedTerms>()?;
    m.add_function(wrap_pyfunction!(grouped::prepare_sum, m)?)?;
    m.add_function(wrap_pyfunction!(gurobi::load, m)?)?;
    m.add_function(wrap_pyfunction!(model::add_vars, m)?)?;
    m.add_function(wrap_pyfunction!(model::add_constrs, m)?)?;
    m.add_function(wrap_pyfunction!(model::add_cached_constrs, m)?)?;
    m.add_function(wrap_pyfunction!(model::get_attr, m)?)?;
    m.add_function(wrap_pyfunction!(model::set_attr, m)?)?;
    m.add_function(wrap_pyfunction!(model::set_objective, m)?)?;
    m.add_function(wrap_pyfunction!(handles::register, m)?)?;
    Ok(())
}
