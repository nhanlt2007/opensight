//! Immutable boosted-tree inference. Keep the exported order and f64 arithmetic.
use pyo3::{exceptions::PyValueError, prelude::*};

type Row = (i32, f64, i32, i32, f64);

#[derive(Debug)]
enum Node {
    Split(usize, f64, usize, usize),
    Leaf(f64),
}

#[pyclass(frozen, module = "opensight._core")]
pub(crate) struct Forest {
    bias: f64,
    trees: Vec<Vec<Node>>,
    width: usize,
}

impl Forest {
    fn build(bias: f64, rows: Vec<Vec<Row>>) -> Result<Self, &'static str> {
        if !bias.is_finite() || rows.is_empty() {
            return Err("invalid ensemble");
        }
        let mut width = 0;
        let mut trees = Vec::with_capacity(rows.len());
        for tree in rows {
            let n = tree.len();
            if n == 0 {
                return Err("empty tree");
            }
            let mut nodes = Vec::with_capacity(n);
            for (i, (feature, cut, left, right, value)) in tree.into_iter().enumerate() {
                if !cut.is_finite() || !value.is_finite() {
                    return Err("non-finite tree value");
                }
                if left == -1 {
                    nodes.push(Node::Leaf(value));
                    continue;
                }
                // Forward edges prohibit cycles. Check both branches before use.
                if feature < 0
                    || [left, right]
                        .iter()
                        .any(|&x| x < 0 || x as usize <= i || x as usize >= n)
                {
                    return Err("invalid split");
                }
                width = width.max(feature as usize + 1);
                nodes.push(Node::Split(
                    feature as usize,
                    cut,
                    left as usize,
                    right as usize,
                ));
            }
            trees.push(nodes);
        }
        Ok(Self { bias, trees, width })
    }

    fn evaluate(&self, features: &[f64]) -> Result<f64, &'static str> {
        if features.len() < self.width {
            return Err("missing tree features");
        }
        let mut score = self.bias;
        for tree in &self.trees {
            let mut i = 0;
            loop {
                match tree[i] {
                    Node::Leaf(value) => {
                        score += value;
                        break;
                    }
                    Node::Split(col, cut, left, right) => {
                        i = if features[col] <= cut { left } else { right };
                    }
                }
            }
        }
        Ok(score)
    }
}

#[pymethods]
impl Forest {
    #[new]
    fn new(bias: f64, trees: Vec<Vec<Row>>) -> PyResult<Self> {
        Self::build(bias, trees).map_err(PyValueError::new_err)
    }

    fn score(&self, values: Vec<f64>) -> PyResult<f64> {
        self.evaluate(&values).map_err(PyValueError::new_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const LEAF: Row = (-2, -2., -1, -1, 1.);
    #[test]
    fn split_includes_boundary_and_accumulates() -> Result<(), &'static str> {
        let model = Forest::build(
            -1.,
            vec![
                vec![(1, 0., 1, 2, 0.), LEAF, (0, 0., -1, 0, -3.)],
                vec![LEAF],
            ],
        )?;
        assert_eq!(model.evaluate(&[0., 0.]), Ok(1.));
        assert_eq!(model.evaluate(&[0., 0.1]), Ok(-3.));
        assert!(model.evaluate(&[0.]).is_err());
        Ok(())
    }
    #[test]
    fn invalid_graph_rejected_at_construction() {
        for (left, right) in [(0, 1), (1, 2), (1, 0), (-2, 1)] {
            assert!(Forest::build(0., vec![vec![(0, 0., left, right, 0.), LEAF]]).is_err());
        }
        assert!(Forest::build(0., vec![vec![]]).is_err());
        assert!(Forest::build(f64::INFINITY, vec![vec![LEAF]]).is_err());
    }
}
