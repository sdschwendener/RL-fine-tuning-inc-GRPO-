//! Group Relative Policy Optimization for a small causal language model.
pub mod math;
mod model;

use model::Model;
pub use model::{Mode, Weights};

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((bits ^ (bits >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub group_size: usize,
    pub completion_len: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub clip: f64,
    pub kl_weight: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            group_size: 16,
            completion_len: 2,
            epochs: 3,
            learning_rate: 0.2,
            clip: 0.2,
            kl_weight: 0.01,
        }
    }
}

#[derive(Debug)]
pub struct Metrics {
    pub mean_reward: f64,
    pub completions: usize,
}

#[derive(Debug)]
pub struct Error(&'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for Error {}

struct Rollout {
    prompt: usize,
    completion: Vec<usize>,
    old_logs: Vec<f64>,
    advantage: f64,
}

/// The initial policy remains fixed as the KL reference. Each call to
/// `train_step` collects fresh groups, then holds their sampling probabilities
/// fixed across the configured optimization epochs.
pub struct Trainer {
    policy: Model,
    reference: Model,
    config: Config,
    rng: Rng,
}

impl Trainer {
    pub fn new(
        vocab: usize,
        width: usize,
        mode: Mode,
        config: Config,
        seed: u64,
    ) -> Result<Self, Error> {
        Self::validate(vocab, width, mode, config)?;
        let policy = Model::new(vocab, width, mode, &mut Rng(seed));
        Ok(Self::from_policy(policy, config, seed))
    }

    /// Initializes both the policy and its fixed reference from existing weights.
    pub fn from_weights(
        weights: Weights,
        mode: Mode,
        config: Config,
        seed: u64,
    ) -> Result<Self, Error> {
        let (vocab, width) = weights
            .dimensions()
            .ok_or(Error("invalid weight shapes or non-finite weights"))?;
        Self::validate(vocab, width, mode, config)?;
        let policy = Model::from_weights(weights, mode, &mut Rng(seed));
        Ok(Self::from_policy(policy, config, seed))
    }

    /// Returns the current policy's weights, with any LoRA update merged into the head.
    pub fn weights(&self) -> Weights {
        self.policy.merged_weights()
    }

    fn validate(vocab: usize, width: usize, mode: Mode, config: Config) -> Result<(), Error> {
        if vocab < 2 || width == 0 {
            return Err(Error(
                "vocabulary must contain at least two tokens and width must be positive",
            ));
        }
        if let Mode::Lora { rank, alpha } = mode {
            if rank == 0 || rank > width.min(vocab) || !alpha.is_finite() || alpha <= 0.0 {
                return Err(Error(
                    "LoRA rank must fit the output matrix and alpha must be finite and positive",
                ));
            }
        }
        if config.group_size < 2
            || config.completion_len == 0
            || config.epochs == 0
            || !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || !(0.0..1.0).contains(&config.clip)
            || !config.kl_weight.is_finite()
            || config.kl_weight < 0.0
        {
            return Err(Error("invalid GRPO configuration"));
        }
        Ok(())
    }

    fn from_policy(policy: Model, config: Config, seed: u64) -> Self {
        Self {
            reference: policy.clone(),
            policy,
            config,
            rng: Rng(seed ^ 0xd1b54a32d192ed03),
        }
    }

    fn validate_prompt(&self, prompt: &[usize]) -> Result<(), Error> {
        if prompt.is_empty() || prompt.iter().any(|&token| token >= self.policy.vocab()) {
            return Err(Error(
                "prompts must be nonempty and contain only vocabulary token IDs",
            ));
        }
        Ok(())
    }

    /// Returns the next-token probability distribution for a tokenized prompt.
    pub fn probabilities(&self, prompt: &[usize]) -> Result<Vec<f64>, Error> {
        self.validate_prompt(prompt)?;
        let hidden = prompt
            .iter()
            .fold(self.policy.zero_hidden(), |state, &token| {
                self.policy.advance(&state, token)
            });
        Ok(self
            .policy
            .log_probs(&hidden)
            .into_iter()
            .map(f64::exp)
            .collect())
    }

    /// Runs one on-policy rollout batch. The reward callback receives the prompt
    /// and the sampled completion separately and must return a finite score.
    pub fn train_step(
        &mut self,
        prompts: &[&[usize]],
        mut reward: impl FnMut(&[usize], &[usize]) -> f64,
    ) -> Result<Metrics, Error> {
        if prompts.is_empty() {
            return Err(Error("provide at least one prompt"));
        }
        for prompt in prompts {
            self.validate_prompt(prompt)?;
        }
        let count = prompts
            .len()
            .checked_mul(self.config.group_size)
            .ok_or(Error("rollout count overflow"))?;
        let observations = count
            .checked_mul(self.config.completion_len)
            .ok_or(Error("token count overflow"))?;
        let mut rng = Rng(self.rng.0);
        let mut rollouts = Vec::with_capacity(count);
        let mut mean_reward = 0.0;
        for (index, &prompt) in prompts.iter().enumerate() {
            let initial = prompt
                .iter()
                .fold(self.policy.zero_hidden(), |state, &token| {
                    self.policy.advance(&state, token)
                });
            let mut scores = Vec::with_capacity(self.config.group_size);
            let start = rollouts.len();
            for _ in 0..self.config.group_size {
                let mut hidden = initial.clone();
                let mut completion = Vec::with_capacity(self.config.completion_len);
                let mut old_logs = Vec::with_capacity(self.config.completion_len);
                for _ in 0..self.config.completion_len {
                    let logs = self.policy.log_probs(&hidden);
                    let mut draw = rng.unit();
                    let token = logs
                        .iter()
                        .position(|log| {
                            draw -= log.exp();
                            draw < 0.0
                        })
                        .unwrap_or(logs.len() - 1);
                    old_logs.push(logs[token]);
                    completion.push(token);
                    hidden = self.policy.advance(&hidden, token);
                }
                let score = reward(prompt, &completion);
                if !score.is_finite() {
                    return Err(Error("reward must be finite"));
                }
                scores.push(score);
                mean_reward += score / count as f64;
                rollouts.push(Rollout {
                    prompt: index,
                    completion,
                    old_logs,
                    advantage: 0.0,
                });
            }
            for (rollout, advantage) in rollouts[start..].iter_mut().zip(group_advantages(&scores))
            {
                rollout.advantage = advantage;
            }
        }
        if !mean_reward.is_finite() {
            return Err(Error("mean reward became non-finite"));
        }

        let mut policy = self.policy.clone();
        for _ in 0..self.config.epochs {
            let mut gradient = policy.zero_gradient();
            for rollout in &rollouts {
                let prompt = prompts[rollout.prompt];
                let mut tokens = prompt.to_vec();
                tokens.extend_from_slice(&rollout.completion[..rollout.completion.len() - 1]);
                let mut states = vec![policy.zero_hidden()];
                let mut reference = self.reference.zero_hidden();
                let mut outputs = Vec::with_capacity(tokens.len());
                for (t, &token) in tokens.iter().enumerate() {
                    let hidden = policy.advance(states.last().unwrap(), token);
                    reference = self.reference.advance(&reference, token);
                    let output = if t + 1 >= prompt.len() {
                        let step = t + 1 - prompt.len();
                        output_gradient(
                            &policy.log_probs(&hidden),
                            &self.reference.log_probs(&reference),
                            rollout.completion[step],
                            rollout.old_logs[step],
                            rollout.advantage,
                            self.config,
                        )
                    } else {
                        vec![0.0; policy.vocab()]
                    };
                    outputs.push(output);
                    states.push(hidden);
                }
                policy.backprop(&tokens, &states, &outputs, &mut gradient);
            }
            policy
                .update(&gradient, self.config.learning_rate / observations as f64)
                .map_err(Error)?;
        }
        self.policy = policy;
        self.rng = rng;
        Ok(Metrics {
            mean_reward,
            completions: count,
        })
    }
}

/// Standardizes finite rewards within a single prompt group.
pub fn group_advantages(scores: &[f64]) -> Vec<f64> {
    let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min >= max {
        return vec![0.0; scores.len()];
    }
    // Scale the spread so large offsets and extreme finite scores are both safe.
    let midpoint = min.midpoint(max);
    let scale = (max - midpoint).max(midpoint - min);
    let mut centered: Vec<_> = scores
        .iter()
        .map(|score| (score - midpoint) / scale)
        .collect();
    let mean = centered.iter().sum::<f64>() / scores.len() as f64;
    for value in &mut centered {
        *value -= mean;
    }
    let std =
        (centered.iter().map(|value| value * value).sum::<f64>() / scores.len() as f64).sqrt();
    centered.into_iter().map(|value| value / std).collect()
}

/// Derivative of the clipped policy objective with respect to the selected token's
/// current log probability. Negate the result when using gradient descent.
pub fn clipped_policy_gradient(current_log: f64, old_log: f64, advantage: f64, clip: f64) -> f64 {
    let ratio = (current_log - old_log).exp();
    let clipped =
        (advantage > 0.0 && ratio > 1.0 + clip) || (advantage < 0.0 && ratio < 1.0 - clip);
    if clipped || advantage == 0.0 {
        0.0
    } else {
        ratio * advantage
    }
}

fn output_gradient(
    current: &[f64],
    reference: &[f64],
    token: usize,
    old_log: f64,
    advantage: f64,
    config: Config,
) -> Vec<f64> {
    let policy = clipped_policy_gradient(current[token], old_log, advantage, config.clip);
    let kl: f64 = current
        .iter()
        .zip(reference)
        .map(|(&log, &anchor)| log.exp() * (log - anchor))
        .sum();
    current
        .iter()
        .zip(reference)
        .enumerate()
        .map(|(index, (&log, &anchor))| {
            let probability = log.exp();
            let selected = f64::from(index == token);
            policy * (selected - probability) - config.kl_weight * probability * (log - anchor - kl)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advantages_depend_on_reward_spread() {
        assert_eq!(group_advantages(&[0.1; 7]), vec![0.0; 7]);
        assert_eq!(group_advantages(&[-1.0, 1.0]), vec![-1.0, 1.0]);
        assert_eq!(group_advantages(&[1e12, 1e12 + 2.0]), vec![-1.0, 1.0]);
        assert_eq!(group_advantages(&[-f64::MAX, f64::MAX]), vec![-1.0, 1.0]);
    }

    #[test]
    fn clipping_blocks_only_updates_beyond_the_advantage_bound() {
        let config = Config {
            kl_weight: 0.0,
            ..Config::default()
        };
        let logs = [0.5_f64.ln(); 2];
        let low_old = 0.25_f64.ln();
        let high_old = 0.9_f64.ln();
        assert_eq!(
            output_gradient(&logs, &logs, 0, low_old, 1.0, config),
            vec![0.0; 2]
        );
        assert_eq!(
            output_gradient(&logs, &logs, 0, high_old, -1.0, config),
            vec![0.0; 2]
        );
        assert!(output_gradient(&logs, &logs, 0, low_old, -1.0, config)[0] < 0.0);
        assert!(output_gradient(&logs, &logs, 0, high_old, 1.0, config)[0] > 0.0);
    }

    #[test]
    fn merged_lora_weights_preserve_policy_probabilities() {
        let config = Config::default();
        let base = Trainer::new(4, 16, Mode::Full, config, 42).unwrap();
        let mode = Mode::Lora {
            rank: 2,
            alpha: 2.0,
        };
        let mut adapter = Trainer::from_weights(base.weights(), mode, config, 42).unwrap();
        assert_eq!(
            base.probabilities(&[0]).unwrap(),
            adapter.probabilities(&[0]).unwrap()
        );
        for _ in 0..10 {
            adapter
                .train_step(&[&[0]], |_, completion| f64::from(completion == [1, 2]))
                .unwrap();
        }
        let merged = Trainer::from_weights(adapter.weights(), Mode::Full, config, 42).unwrap();
        let original = adapter.probabilities(&[0, 1]).unwrap();
        assert_ne!(original, base.probabilities(&[0, 1]).unwrap());
        for (expected, actual) in original.iter().zip(merged.probabilities(&[0, 1]).unwrap()) {
            assert!((expected - actual).abs() < 1e-12);
        }
    }

    #[test]
    fn both_modes_learn_a_two_token_completion() {
        for mode in [
            Mode::Full,
            Mode::Lora {
                rank: 2,
                alpha: 2.0,
            },
        ] {
            let mut trainer = Trainer::new(4, 16, mode, Config::default(), 42).unwrap();
            let success = |trainer: &Trainer| {
                trainer.probabilities(&[0]).unwrap()[1] * trainer.probabilities(&[0, 1]).unwrap()[2]
            };
            let before = success(&trainer);
            for _ in 0..150 {
                let metrics = trainer
                    .train_step(&[&[0]], |_, completion| f64::from(completion == [1, 2]))
                    .unwrap();
                assert_eq!(metrics.completions, 16);
            }
            let after = success(&trainer);
            assert!(
                after > 0.8 && after > before,
                "{mode:?}: {before} -> {after}"
            );
        }
    }
}
