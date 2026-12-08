use crate::Rng;

type Matrix = Vec<Vec<f64>>;

fn zeros(rows: usize, columns: usize) -> Matrix {
    vec![vec![0.0; columns]; rows]
}

fn random(rows: usize, columns: usize, rng: &mut Rng) -> Matrix {
    let scale = (columns as f64).sqrt().recip();
    (0..rows)
        .map(|_| {
            (0..columns)
                .map(|_| (2.0 * rng.unit() - 1.0) * scale)
                .collect()
        })
        .collect()
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// Train all base parameters, or train a low-rank adapter on the output projection.
#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Full,
    Lora { rank: usize, alpha: f64 },
}

/// Row-major parameters for the supported causal recurrent model.
#[derive(Clone, Debug)]
pub struct Weights {
    /// One row per token, with one column per hidden unit.
    pub embedding: Vec<Vec<f64>>,
    /// One row and column per hidden unit.
    pub recurrent: Vec<Vec<f64>>,
    /// One row per output token, with one column per hidden unit.
    pub head: Vec<Vec<f64>>,
}

impl Weights {
    pub(crate) fn dimensions(&self) -> Option<(usize, usize)> {
        let vocab = self.embedding.len();
        let width = self.recurrent.len();
        if self.head.len() != vocab
            || self
                .embedding
                .iter()
                .chain(&self.recurrent)
                .chain(&self.head)
                .any(|row| row.len() != width || row.iter().any(|value| !value.is_finite()))
        {
            return None;
        }
        Some((vocab, width))
    }
}

#[derive(Clone)]
struct Adapter {
    down: Matrix,
    up: Matrix,
    scale: f64,
}

#[derive(Clone)]
pub(crate) struct Model {
    embedding: Matrix,
    recurrent: Matrix,
    head: Matrix,
    adapter: Option<Adapter>,
}

impl Model {
    pub(crate) fn new(vocab: usize, width: usize, mode: Mode, rng: &mut Rng) -> Self {
        let weights = Weights {
            embedding: random(vocab, width, rng),
            recurrent: random(width, width, rng),
            head: random(vocab, width, rng),
        };
        Self::from_weights(weights, mode, rng)
    }

    pub(crate) fn from_weights(weights: Weights, mode: Mode, rng: &mut Rng) -> Self {
        let Weights {
            embedding,
            recurrent,
            head,
        } = weights;
        let vocab = head.len();
        let width = recurrent.len();
        let adapter = match mode {
            Mode::Full => None,
            Mode::Lora { rank, alpha } => Some(Adapter {
                down: random(rank, width, rng),
                up: zeros(vocab, rank),
                scale: alpha / rank as f64,
            }),
        };
        Self {
            embedding,
            recurrent,
            head,
            adapter,
        }
    }

    pub(crate) fn merged_weights(&self) -> Weights {
        let mut head = self.head.clone();
        if let Some(adapter) = &self.adapter {
            for (row, up) in head.iter_mut().zip(&adapter.up) {
                for (&coefficient, down) in up.iter().zip(&adapter.down) {
                    for (value, &weight) in row.iter_mut().zip(down) {
                        *value += adapter.scale * coefficient * weight;
                    }
                }
            }
        }
        Weights {
            embedding: self.embedding.clone(),
            recurrent: self.recurrent.clone(),
            head,
        }
    }

    pub(crate) fn vocab(&self) -> usize {
        self.head.len()
    }

    pub(crate) fn zero_hidden(&self) -> Vec<f64> {
        vec![0.0; self.recurrent.len()]
    }

    pub(crate) fn advance(&self, previous: &[f64], token: usize) -> Vec<f64> {
        self.recurrent
            .iter()
            .zip(&self.embedding[token])
            .map(|(row, input)| (dot(row, previous) + input).tanh())
            .collect()
    }

    pub(crate) fn log_probs(&self, hidden: &[f64]) -> Vec<f64> {
        let mut logits: Vec<_> = self.head.iter().map(|row| dot(row, hidden)).collect();
        if let Some(adapter) = &self.adapter {
            let low_rank: Vec<_> = adapter.down.iter().map(|row| dot(row, hidden)).collect();
            for (logit, row) in logits.iter_mut().zip(&adapter.up) {
                *logit += adapter.scale * dot(row, &low_rank);
            }
        }
        let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let log_sum = logits
            .iter()
            .map(|value| (value - max).exp())
            .sum::<f64>()
            .ln();
        for value in &mut logits {
            *value = (*value - max) - log_sum;
        }
        logits
    }

    pub(crate) fn zero_gradient(&self) -> Self {
        Self {
            embedding: zeros(self.vocab(), self.recurrent.len()),
            recurrent: zeros(self.recurrent.len(), self.recurrent.len()),
            head: zeros(self.vocab(), self.recurrent.len()),
            adapter: self.adapter.as_ref().map(|adapter| Adapter {
                down: zeros(adapter.down.len(), self.recurrent.len()),
                up: zeros(self.vocab(), adapter.down.len()),
                scale: adapter.scale,
            }),
        }
    }

    pub(crate) fn backprop(
        &self,
        tokens: &[usize],
        states: &[Vec<f64>],
        output_grads: &[Vec<f64>],
        gradient: &mut Self,
    ) {
        if let (Some(adapter), Some(update)) = (&self.adapter, &mut gradient.adapter) {
            for (hidden, output) in states[1..].iter().zip(output_grads) {
                let low_rank: Vec<_> = adapter.down.iter().map(|row| dot(row, hidden)).collect();
                let mut low_grad = vec![0.0; low_rank.len()];
                for ((up, update_row), &derivative) in
                    adapter.up.iter().zip(&mut update.up).zip(output)
                {
                    for (k, value) in update_row.iter_mut().enumerate() {
                        *value += adapter.scale * derivative * low_rank[k];
                        low_grad[k] += adapter.scale * derivative * up[k];
                    }
                }
                for (row, derivative) in update.down.iter_mut().zip(low_grad) {
                    for (value, input) in row.iter_mut().zip(hidden) {
                        *value += derivative * input;
                    }
                }
            }
            return;
        }

        let mut carried = self.zero_hidden();
        for (t, (&token, output)) in tokens.iter().zip(output_grads).enumerate().rev() {
            let hidden = &states[t + 1];
            let previous = &states[t];
            for ((row, update), &derivative) in self.head.iter().zip(&mut gradient.head).zip(output)
            {
                for (((value, carry), &weight), &input) in
                    update.iter_mut().zip(&mut carried).zip(row).zip(hidden)
                {
                    *value += derivative * input;
                    *carry += derivative * weight;
                }
            }
            let mut next = self.zero_hidden();
            for (i, (&carry, &activation)) in carried.iter().zip(hidden).enumerate() {
                let derivative = carry * (1.0 - activation * activation);
                gradient.embedding[token][i] += derivative;
                for (j, value) in next.iter_mut().enumerate() {
                    gradient.recurrent[i][j] += derivative * previous[j];
                    *value += derivative * self.recurrent[i][j];
                }
            }
            carried = next;
        }
    }

    pub(crate) fn update(&mut self, gradient: &Self, rate: f64) -> Result<(), &'static str> {
        fn apply(values: &mut Matrix, grad: &Matrix, rate: f64) -> Result<(), &'static str> {
            for (value, derivative) in values.iter_mut().flatten().zip(grad.iter().flatten()) {
                *value += rate * derivative;
                if !value.is_finite() {
                    return Err("parameter update became non-finite");
                }
            }
            Ok(())
        }
        if let (Some(adapter), Some(grad)) = (&mut self.adapter, &gradient.adapter) {
            apply(&mut adapter.up, &grad.up, rate)?;
            apply(&mut adapter.down, &grad.down, rate)?;
        } else {
            apply(&mut self.embedding, &gradient.embedding, rate)?;
            apply(&mut self.recurrent, &gradient.recurrent, rate)?;
            apply(&mut self.head, &gradient.head, rate)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backprop_matches_finite_differences() {
        for mode in [
            Mode::Full,
            Mode::Lora {
                rank: 2,
                alpha: 3.0,
            },
        ] {
            let mut model = Model::new(3, 4, mode, &mut Rng(17));
            if let Some(adapter) = &mut model.adapter {
                adapter.up[0][0] = 0.2;
            }
            let objective = |model: &Model| {
                let first = model.advance(&model.zero_hidden(), 0);
                let hidden = model.advance(&first, 1);
                // This zero-sum log-probability combination equals the same
                // combination of raw logits.
                let logs = model.log_probs(&hidden);
                logs[0] - logs[1]
            };
            let first = model.advance(&model.zero_hidden(), 0);
            let states = vec![model.zero_hidden(), first.clone(), model.advance(&first, 1)];
            let outputs = vec![vec![0.0; 3], vec![1.0, -1.0, 0.0]];
            let mut gradient = model.zero_gradient();
            model.backprop(&[0, 1], &states, &outputs, &mut gradient);
            let mut perturbation = model.zero_gradient();
            if let Some(adapter) = &mut perturbation.adapter {
                adapter.down[0][0] = 1.0;
                adapter.up[1][0] = 1.0;
            } else {
                perturbation.embedding[0][1] = 1.0;
                perturbation.recurrent[0][1] = 1.0;
                perturbation.head[0][0] = 1.0;
            }
            let mut plus = model.clone();
            let mut minus = model;
            plus.update(&perturbation, 1e-6).unwrap();
            minus.update(&perturbation, -1e-6).unwrap();
            let numerical = (objective(&plus) - objective(&minus)) / 2e-6;
            let analytical = match gradient.adapter {
                Some(adapter) => adapter.down[0][0] + adapter.up[1][0],
                None => gradient.embedding[0][1] + gradient.recurrent[0][1] + gradient.head[0][0],
            };
            assert!((numerical - analytical).abs() < 1e-8);
        }
    }

    #[test]
    fn lora_update_preserves_base_weights() {
        let mut model = Model::new(
            3,
            4,
            Mode::Lora {
                rank: 2,
                alpha: 2.0,
            },
            &mut Rng(7),
        );
        let before = model.clone();
        let mut gradient = model.zero_gradient();
        gradient.adapter.as_mut().unwrap().up[0][0] = 1.0;
        model.update(&gradient, 0.1).unwrap();
        assert_eq!(model.embedding, before.embedding);
        assert_eq!(model.recurrent, before.recurrent);
        assert_eq!(model.head, before.head);
        assert_ne!(model.adapter.unwrap().up, before.adapter.unwrap().up);
    }
}
