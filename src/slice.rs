//! Orthonormal frame in R^4. Columns 0,1 span the visible slice plane;
//! columns 2,3 are the hidden directions. (Stage 2: column 2 becomes the 3D depth axis.)

#[derive(Clone, Copy)]
pub struct Frame4 {
    cols: [[f64; 4]; 4],
}

impl Frame4 {
    pub fn identity() -> Self {
        Self::from_axes([0, 1, 2, 3])
    }

    /// Frame whose j-th column is the standard basis vector e_{axes[j]}.
    pub fn from_axes(axes: [usize; 4]) -> Self {
        let mut cols = [[0.0; 4]; 4];
        for (j, &a) in axes.iter().enumerate() {
            cols[j][a] = 1.0;
        }
        Self { cols }
    }

    pub fn from_cols(cols: [[f64; 4]; 4]) -> Self {
        let mut f = Self { cols };
        f.reorthonormalize();
        f
    }

    pub fn col(&self, j: usize) -> [f64; 4] {
        self.cols[j]
    }

    /// Rotate frame columns i and j by angle theta within their span.
    pub fn rotate(&mut self, i: usize, j: usize, theta: f64) {
        let (s, c) = theta.sin_cos();
        let (a, b) = (self.cols[i], self.cols[j]);
        for k in 0..4 {
            self.cols[i][k] = c * a[k] + s * b[k];
            self.cols[j][k] = -s * a[k] + c * b[k];
        }
    }

    /// Exchange two frame columns (e.g. 3D depth axis <-> hidden axis).
    pub fn swap_cols(&mut self, i: usize, j: usize) {
        self.cols.swap(i, j);
    }

    /// Visible plane <-> hidden plane.
    pub fn swap_planes(&mut self) {
        self.cols.swap(0, 2);
        self.cols.swap(1, 3);
    }

    /// Gram–Schmidt, to stop drift from accumulated rotations.
    pub fn reorthonormalize(&mut self) {
        for j in 0..4 {
            for i in 0..j {
                let d: f64 = (0..4).map(|k| self.cols[i][k] * self.cols[j][k]).sum();
                for k in 0..4 {
                    self.cols[j][k] -= d * self.cols[i][k];
                }
            }
            let n: f64 = self.cols[j].iter().map(|x| x * x).sum::<f64>().sqrt();
            for k in 0..4 {
                self.cols[j][k] /= n;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotation_stays_orthonormal() {
        let mut f = Frame4::identity();
        let pairs = [(0, 2), (1, 3), (0, 3), (1, 2), (0, 1), (2, 3)];
        for t in 0..1000 {
            let (i, j) = pairs[t % 6];
            f.rotate(i, j, 0.01 * t as f64);
        }
        f.reorthonormalize();
        for i in 0..4 {
            for j in 0..4 {
                let d: f64 = (0..4).map(|k| f.col(i)[k] * f.col(j)[k]).sum();
                assert!((d - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }
}
