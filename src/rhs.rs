//! Insert one row-specific RHS variable into a bulk CSR, without Python term objects.

use std::ffi::c_int;

type Csr = (Vec<usize>, Vec<c_int>, Vec<f64>);

/// Append each RHS variable with a negated coefficient, keeping LHS term and row order.
/// Returns `None` for mismatched lengths, invalid offsets or an overflowing term count.
pub(crate) fn append(
    cbeg: &[usize],
    cind: &[c_int],
    cval: &[f64],
    rhs_ind: &[c_int],
    rhs_coef: &[f64],
) -> Option<Csr> {
    if rhs_ind.len() != cbeg.len() || rhs_coef.len() != cbeg.len() || cind.len() != cval.len() {
        return None;
    }
    let nnz = cind.len().checked_add(cbeg.len())?;
    let mut beg = Vec::with_capacity(cbeg.len());
    let mut ind = Vec::with_capacity(nnz);
    let mut val = Vec::with_capacity(nnz);
    for (row, &start) in cbeg.iter().enumerate() {
        let end = cbeg.get(row + 1).copied().unwrap_or(cind.len());
        beg.push(ind.len());
        ind.extend_from_slice(cind.get(start..end)?);
        val.extend_from_slice(cval.get(start..end)?);
        ind.push(rhs_ind[row]);
        val.push(-rhs_coef[row]);
    }
    Some((beg, ind, val))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_lhs_rows_get_their_own_rhs() {
        assert_eq!(
            append(
                &[0, 2, 4],
                &[0, 1, 0, 1, 2],
                &[1.0, 2.0, 1.0, 2.0, 3.0],
                &[3, 4, 5],
                &[5.0, 8.0, 7.0]
            ),
            Some((
                vec![0, 3, 6],
                vec![0, 1, 3, 0, 1, 4, 2, 5],
                vec![1.0, 2.0, -5.0, 1.0, 2.0, -8.0, 3.0, -7.0]
            ))
        );
    }

    #[test]
    fn kept_empty_rows_receive_rhs_terms() {
        assert_eq!(
            append(
                &[0, 0, 1, 1],
                &[0],
                &[2.0],
                &[1, 2, 3, 4],
                &[1.0, 0.0, -3.0, 4.0]
            ),
            Some((
                vec![0, 1, 3, 4],
                vec![1, 0, 2, 3, 4],
                vec![-1.0, 2.0, -0.0, 3.0, -4.0]
            ))
        );
        assert_eq!(
            append(&[], &[], &[], &[], &[]),
            Some((vec![], vec![], vec![]))
        );
    }

    #[test]
    fn invalid_lengths_and_offsets_are_rejected() {
        assert_eq!(append(&[0], &[], &[], &[], &[1.0]), None);
        assert_eq!(append(&[0], &[], &[], &[0], &[]), None);
        assert_eq!(append(&[0], &[0], &[], &[0], &[1.0]), None);
        assert_eq!(append(&[1, 0], &[0], &[1.0], &[0, 0], &[1.0, 1.0]), None);
        assert_eq!(append(&[2], &[0], &[1.0], &[0], &[1.0]), None);
    }
}
