use rust_grpo::{clipped_policy_gradient, group_advantages};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::error::Error;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Job {
    model: String,
    revision: Option<String>,
    dataset: String,
    output: String,
    mode: String,
    device: String,
    reference_device: Option<String>,
    gpu_memory_gib: Vec<u32>,
    trust_tokenizer_code: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    dtype: String,
    group_size: usize,
    rollout_batch_size: usize,
    max_new_tokens: usize,
    max_context: usize,
    steps: usize,
    epochs: usize,
    learning_rate: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    warmup_steps: Option<usize>,
    /// Prompt groups whose gradients each optimizer step combines.
    #[serde(skip_serializing_if = "is_one")]
    prompts_per_step: usize,
    /// Answers that never reached a stop token earn nothing in training.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    require_stop: bool,
    /// In training, a rewarded answer loses this share of its reward at
    /// `max_new_tokens`, in proportion to its length, so shorter ones win.
    #[serde(skip_serializing_if = "is_zero")]
    length_penalty: f64,
    optimizer: String,
    clip: f64,
    kl_weight: f64,
    seed: u64,
    lora_rank: usize,
    lora_alpha: usize,
    lora_targets: Vec<String>,
    /// A teacher checkpoint with the student's tokenizer. Training then
    /// distills on policy: each sampled token's advantage is the teacher's
    /// log-probability minus the student's, and rewards are only reported.
    #[serde(skip_serializing_if = "Option::is_none")]
    teacher: Option<String>,
    /// A PEFT LoRA adapter for `model` to start from instead of a new one.
    #[serde(skip_serializing_if = "Option::is_none")]
    adapter: Option<String>,
    gradient_checkpointing: bool,
    merge_lora: bool,
    reward_program: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    answer_marker: Option<String>,
    #[serde(skip_serializing)]
    worker_timeout_seconds: u64,
    #[serde(skip_serializing)]
    reward_timeout_seconds: u64,
    eval_dataset: Option<String>,
    /// Where to write the mean reward of each evaluation prompt, in dataset order.
    #[serde(skip_serializing)]
    eval_rewards: Option<String>,
    /// Where to write every evaluation answer with its reward, as JSON lines.
    #[serde(skip_serializing)]
    eval_answers: Option<String>,
    /// Sampling for evaluation only; training always samples at 1.0. A
    /// temperature of 0 decodes greedily.
    #[serde(skip_serializing)]
    eval_temperature: f64,
    #[serde(skip_serializing)]
    eval_top_p: f64,
    resume_from: Option<String>,
    checkpoint_dir: Option<String>,
    checkpoint_every: usize,
}

impl Default for Job {
    fn default() -> Self {
        Self {
            model: String::new(),
            revision: None,
            dataset: String::new(),
            output: String::new(),
            mode: "lora".into(),
            device: "auto".into(),
            reference_device: None,
            gpu_memory_gib: Vec::new(),
            trust_tokenizer_code: false,
            enable_thinking: None,
            dtype: "auto".into(),
            group_size: 4,
            rollout_batch_size: 1,
            max_new_tokens: 16,
            max_context: 1024,
            steps: 10,
            epochs: 2,
            learning_rate: 1e-4,
            warmup_steps: None,
            prompts_per_step: 1,
            require_stop: false,
            length_penalty: 0.0,
            optimizer: "adamw".into(),
            clip: 0.2,
            kl_weight: 0.01,
            seed: 42,
            lora_rank: 8,
            lora_alpha: 16,
            lora_targets: vec!["all-linear".into()],
            adapter: None,
            teacher: None,
            gradient_checkpointing: false,
            merge_lora: false,
            reward_program: None,
            answer_marker: None,
            worker_timeout_seconds: 3600,
            reward_timeout_seconds: 300,
            eval_dataset: None,
            eval_rewards: None,
            eval_answers: None,
            eval_temperature: 1.0,
            eval_top_p: 1.0,
            resume_from: None,
            checkpoint_dir: None,
            checkpoint_every: 0,
        }
    }
}

impl Job {
    fn validate(&self) -> Result<()> {
        if self.model.is_empty() || self.dataset.is_empty() || self.output.is_empty() {
            return Err("model, dataset, and output are required".into());
        }
        if let Some(marker) = &self.answer_marker {
            if marker.trim().is_empty() || self.reward_program.is_some() {
                return Err(
                    "answer_marker must be nonempty and requires the built-in reward".into(),
                );
            }
        }
        if self.checkpoint_dir.is_some() != (self.checkpoint_every > 0) {
            return Err("set checkpoint_dir and a positive checkpoint_every together".into());
        }
        if let Some(dir) = &self.checkpoint_dir {
            if std::path::absolute(dir)?.starts_with(std::path::absolute(&self.output)?) {
                return Err("checkpoint_dir must be outside the final output directory".into());
            }
        }
        if Path::new(&self.output).exists() {
            return Err("output must be a new directory".into());
        }
        if !matches!(self.mode.as_str(), "full" | "lora")
            || !matches!(self.dtype.as_str(), "auto" | "float32" | "bfloat16")
            || !matches!(self.optimizer.as_str(), "adamw" | "adafactor")
            || self.group_size < 2
            || self.prompts_per_step == 0
            || !(0.0..=1.0).contains(&self.length_penalty)
            || self.rollout_batch_size == 0
            || self.max_new_tokens == 0
            || self.max_context <= self.max_new_tokens
            || (self.steps == 0 && self.eval_dataset.is_none())
            || self.epochs == 0
            || self.worker_timeout_seconds == 0
            || self.reward_timeout_seconds == 0
            || !(self.eval_temperature.is_finite() && self.eval_temperature >= 0.0)
            || !(self.eval_top_p > 0.0 && self.eval_top_p <= 1.0)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
            || !(0.0..1.0).contains(&self.clip)
            || !self.kl_weight.is_finite()
            || self.kl_weight < 0.0
            || (self.mode == "lora"
                && (self.lora_rank == 0 || self.lora_alpha == 0 || self.lora_targets.is_empty()))
            || (self.mode == "full" && (self.merge_lora || self.adapter.is_some()))
        {
            return Err("invalid training configuration".into());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Example {
    prompt: Option<String>,
    messages: Option<Vec<Message>>,
    answer: String,
    /// Other answers that earn full reward.
    #[serde(default)]
    alternate_answers: Vec<String>,
    #[serde(default)]
    verifier: Verifier,
}

impl Example {
    fn accepts(&self, text: &str) -> bool {
        let Some(key) = self.verifier.key(text) else {
            return false;
        };
        self.answers()
            .any(|answer| self.verifier.key(answer).as_ref() == Some(&key))
    }

    fn answers(&self) -> impl Iterator<Item = &String> {
        std::iter::once(&self.answer).chain(&self.alternate_answers)
    }
}

/// How the built-in reward compares text. The first three match Hearth's.
#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Verifier {
    #[default]
    Exact,
    Integer,
    /// The last line must be the only one that starts with `Final:`.
    FinalLine,
    /// The final answer of a math solution, compared as an exact value: see
    /// `rust_grpo::math`. Hearth has no equivalent.
    Math,
}

impl Verifier {
    /// The part of `text` to compare, or `None` if it breaks the format.
    fn key(self, text: &str) -> Option<String> {
        let text = text.trim();
        match self {
            Self::Exact => (!text.is_empty()).then(|| text.to_owned()),
            Self::Integer => text.parse::<i128>().ok().map(|n| n.to_string()),
            Self::FinalLine => {
                let mut lines = text.lines().rev();
                let value = lines.next()?.trim_start().strip_prefix("Final:")?.trim();
                let repeated = lines.any(|line| line.trim_start().starts_with("Final:"));
                (!value.is_empty() && !repeated).then(|| value.to_owned())
            }
            Self::Math => rust_grpo::math::key(text),
        }
    }
}

#[derive(Deserialize, serde::Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct Rollout {
    tokens: Vec<i64>,
    old: Vec<f64>,
    text: String,
    /// Whether the answer ended with a stop token rather than the length limit.
    #[serde(default = "yes")]
    stopped: bool,
}

fn yes() -> bool {
    true
}

fn is_one(n: &usize) -> bool {
    *n == 1
}

fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

/// Training-only reward shaping: no reward without a stop, and less for length.
fn shape(job: &Job, rollouts: &[Rollout], rewards: &mut [f64]) {
    for (reward, rollout) in rewards.iter_mut().zip(rollouts) {
        if job.require_stop && !rollout.stopped {
            *reward = 0.0;
        } else if *reward > 0.0 {
            *reward *=
                1.0 - job.length_penalty * rollout.tokens.len() as f64 / job.max_new_tokens as f64;
        }
    }
}

struct Backend {
    child: Child,
    input: mpsc::Sender<String>,
    output: mpsc::Receiver<std::io::Result<String>>,
    timeout: Duration,
}

impl Backend {
    fn spawn(timeout_seconds: u64) -> Result<Self> {
        let python = std::env::var_os("GRPO_PYTHON").unwrap_or_else(|| "python3".into());
        let worker = std::env::var_os("GRPO_WORKER").unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("python/hf_worker.py")
                .into_os_string()
        });
        let mut child = Command::new(python)
            .arg(worker)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().ok_or("worker stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("worker stdout unavailable")?;
        let (input, requests) = mpsc::channel::<String>();
        let (responses, output) = mpsc::channel();
        // Keep both pipe writes and reads inside the request deadline.
        std::thread::spawn(move || {
            let mut lines = BufReader::new(stdout).lines();
            for request in requests {
                if writeln!(stdin, "{request}").is_err() {
                    break;
                }
                let Some(line) = lines.next() else { break };
                if responses.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            input,
            output,
            timeout: Duration::from_secs(timeout_seconds),
        })
    }

    fn call<T: DeserializeOwned>(&mut self, request: Value) -> Result<T> {
        let timeout = request["reward_timeout_seconds"]
            .as_u64()
            .map(|seconds| Duration::from_secs(seconds.saturating_add(5)))
            .unwrap_or(self.timeout);
        self.input.send(request.to_string())?;
        let line = self
            .output
            .recv_timeout(timeout)
            .map_err(|error| match error {
                mpsc::RecvTimeoutError::Timeout => {
                    format!("worker timed out during {}", request["op"])
                }
                mpsc::RecvTimeoutError::Disconnected => {
                    "Hugging Face worker closed its response stream".into()
                }
            })??;
        let response: Value = serde_json::from_str(&line)?;
        if let Some(error) = response.get("error").and_then(Value::as_str) {
            return Err(format!("Hugging Face worker: {error}").into());
        }
        Ok(serde_json::from_value(
            response
                .get("result")
                .ok_or("missing worker result")?
                .clone(),
        )?)
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn rewards(
    job: &Job,
    row: &Example,
    rollouts: &[Rollout],
    backend: &mut Backend,
) -> Result<Vec<f64>> {
    let Some(program) = &job.reward_program else {
        return Ok(rollouts
            .iter()
            .map(|rollout| f64::from(row.accepts(&rollout.text)))
            .collect());
    };
    let request = json!({
        "prompt": row.prompt, "messages": row.messages, "answer": row.answer,
        "alternate_answers": row.alternate_answers, "verifier": row.verifier,
        "completions": rollouts.iter().map(|rollout| &rollout.text).collect::<Vec<_>>()
    });
    let scores: Vec<f64> = backend.call(json!({
        "op": "reward", "program": program, "reward_timeout_seconds": job.reward_timeout_seconds,
        "payload": request
    }))?;
    if scores.len() != rollouts.len() || scores.iter().any(|score| !score.is_finite()) {
        return Err("reward program must return one finite number per completion".into());
    }
    Ok(scores)
}

fn load_examples(path: &str) -> Result<Vec<Example>> {
    let text = std::fs::read_to_string(path)?;
    let examples = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| {
            serde_json::from_str::<Example>(line)
                .map_err(|error| format!("dataset line {}: {error}", i + 1))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if examples.is_empty()
        || examples.iter().any(|row| {
            row.prompt.is_some() == row.messages.is_some()
                || row
                    .prompt
                    .as_ref()
                    .is_some_and(|prompt| prompt.trim().is_empty())
                || row.messages.as_ref().is_some_and(Vec::is_empty)
                || row.answer.trim().is_empty()
        })
    {
        return Err("dataset requires examples with one nonempty prompt or messages field and a nonempty answer".into());
    }
    if let Some(row) = examples.iter().position(|row| {
        row.answers()
            .any(|answer| row.verifier.key(answer).is_none())
    }) {
        return Err(format!(
            "dataset example {}: every answer must fit its verifier",
            row + 1
        )
        .into());
    }

    Ok(examples)
}

fn sample_group(
    job: &Job,
    row: &Example,
    backend: &mut Backend,
    eval_seed: Option<u64>,
) -> Result<(Vec<i64>, Vec<Rollout>)> {
    let prompt: Vec<i64> = backend.call(json!({
        "op": "encode", "prompt": row.prompt, "messages": row.messages,
        "limit": job.max_context - job.max_new_tokens
    }))?;
    let mut rollouts = Vec::new();
    while rollouts.len() < job.group_size {
        let count = job.rollout_batch_size.min(job.group_size - rollouts.len());
        let mut request =
            json!({"op": "sample", "prompt": prompt, "count": count, "length": job.max_new_tokens});
        if let Some(seed) = eval_seed {
            request["op"] = json!("eval_sample");
            request["seed"] = json!(seed.wrapping_add(rollouts.len() as u64));
            request["temperature"] = json!(job.eval_temperature);
            request["top_p"] = json!(job.eval_top_p);
        }
        let batch: Vec<Rollout> = backend.call(request)?;
        if batch.len() != count
            || batch.iter().any(|r| {
                r.tokens.is_empty()
                    || r.tokens.len() != r.old.len()
                    || r.old.iter().any(|log| !log.is_finite())
            })
        {
            return Err("invalid rollout response".into());
        }
        rollouts.extend(batch);
    }
    Ok((prompt, rollouts))
}

fn evaluate(
    job: &Job,
    rows: &[Example],
    backend: &mut Backend,
    step: usize,
    rank: usize,
    world: usize,
) -> Result<()> {
    let mut scores = vec![0.0; rows.len()];
    let mut answers = String::new();
    for i in (rank..rows.len()).step_by(world) {
        let row = &rows[i];
        let seed = job
            .seed
            .wrapping_add((i as u64).wrapping_mul(job.group_size as u64));
        let (_, rollouts) = sample_group(job, row, backend, Some(seed))?;
        let rewards = rewards(job, row, &rollouts, backend)?;
        scores[i] = rewards.iter().sum::<f64>() / rewards.len() as f64;
        for (rollout, reward) in rollouts.iter().zip(&rewards) {
            // The verifier's key lets the reader count matching answers (majority voting).
            let key = job
                .reward_program
                .is_none()
                .then(|| row.verifier.key(&rollout.text))
                .flatten();
            answers += &json!({"prompt": i, "answer": rollout.text, "reward": reward, "key": key})
                .to_string();
            answers.push('\n');
        }
    }
    if let Some(path) = &job.eval_answers {
        // Each rank scored its own prompts, so each writes its own file.
        let path = if world > 1 {
            format!("{path}.rank{rank}")
        } else {
            path.clone()
        };
        std::fs::write(path, answers)?;
    }
    if world > 1 {
        // Each prompt was scored by one rank, so its sum over ranks is its score.
        let means: Vec<f64> = backend.call(json!({"op": "rank_means", "values": scores}))?;
        scores = means.into_iter().map(|mean| mean * world as f64).collect();
    }
    if rank == 0 {
        println!(
            "evaluation step {step} prompts {} mean_reward {:.6}",
            rows.len(),
            scores.iter().sum::<f64>() / rows.len() as f64
        );
        if let Some(path) = &job.eval_rewards {
            std::fs::write(path, json!(scores).to_string())?;
        }
    }
    Ok(())
}

fn train(path: &str) -> Result<()> {
    let job: Job = serde_json::from_reader(std::fs::File::open(path)?)?;
    job.validate()?;
    let examples = load_examples(&job.dataset)?;
    let evaluation = job.eval_dataset.as_deref().map(load_examples).transpose()?;
    let mut backend = Backend::spawn(job.worker_timeout_seconds)?;
    let mut request = serde_json::to_value(&job)?;
    request["op"] = json!("load");
    let info: Value = backend.call(request)?;
    let rank: usize = serde_json::from_value(info["rank"].clone())?;
    let world: usize = serde_json::from_value(info["world_size"].clone())?;
    let start: usize = serde_json::from_value(info["completed_steps"].clone())?;
    if start > job.steps {
        return Err("checkpoint has already passed the requested total steps".into());
    }
    if rank == 0 {
        println!("backend {info}");
    }
    if let Some(rows) = evaluation.as_ref().filter(|_| start < job.steps) {
        evaluate(&job, rows, &mut backend, start, rank, world)?;
    }
    for step in start..job.steps {
        // Each step takes the next prompts_per_step prompts on every rank.
        let mut groups = Vec::new();
        for slot in 0..job.prompts_per_step {
            let example = step
                .checked_mul(job.prompts_per_step)
                .and_then(|n| n.checked_add(slot))
                .and_then(|n| n.checked_mul(world))
                .and_then(|n| n.checked_add(rank))
                .ok_or("prompt index overflow")?;
            let row = &examples[example % examples.len()];
            let (prompt, rollouts) = sample_group(&job, row, &mut backend, None)?;
            let mut rewards = rewards(&job, row, &rollouts, &mut backend)?;
            shape(&job, &rollouts, &mut rewards);
            // One advantage per sampled token: the group's for GRPO, the
            // teacher's preference over the student's own choice for distillation.
            let advantages: Vec<Vec<f64>> = if job.teacher.is_some() {
                let mut per_token = Vec::new();
                for rollout in &rollouts {
                    let teacher: Vec<f64> = backend.call(json!({
                        "op": "teacher_scores", "prompt": prompt, "completion": rollout.tokens
                    }))?;
                    if teacher.len() != rollout.old.len()
                        || teacher.iter().any(|log| !log.is_finite())
                    {
                        return Err("invalid teacher score response".into());
                    }
                    per_token.push(
                        teacher
                            .iter()
                            .zip(&rollout.old)
                            .map(|(t, s)| t - s)
                            .collect(),
                    );
                }
                per_token
            } else {
                let group = group_advantages(&rewards);
                rollouts
                    .iter()
                    .zip(group)
                    .map(|(r, a)| vec![a; r.tokens.len()])
                    .collect()
            };
            groups.push((prompt, rollouts, rewards, advantages));
        }
        // A tied group still takes part in a mixed step, with zero advantage, so
        // every rank makes the same number of backward passes, as data parallel
        // training requires.
        let answers = || groups.iter().flat_map(|g| &g.1);
        let count = (job.prompts_per_step * job.group_size) as f64;
        let local = [
            answers().map(|r| r.tokens.len()).sum::<usize>() as f64,
            groups.iter().flat_map(|g| &g.2).sum::<f64>() / count,
            groups
                .iter()
                .filter(|g| g.3.iter().flatten().all(|&a| a == 0.0))
                .count() as f64
                / job.prompts_per_step as f64,
            answers().map(|r| r.tokens.len()).sum::<usize>() as f64 / count,
            answers().filter(|r| !r.stopped).count() as f64 / count,
            // The sampled estimate of reverse KL from the teacher, per token.
            -groups
                .iter()
                .flat_map(|g| g.3.iter().flatten())
                .sum::<f64>()
                / answers().map(|r| r.tokens.len()).sum::<usize>().max(1) as f64,
        ];
        let [tokens, mean_reward, tied_fraction, answer_length, truncated_fraction, teacher_kl] =
            if world == 1 {
                local
            } else {
                backend.call(json!({"op": "rank_means", "values": local}))?
            };
        // Without a preferred answer, only the KL penalty and Adam's momentum would
        // move the weights, and momentum can carry them away from the reference.
        let skipped = tied_fraction == 1.0;
        let warmup = job.warmup_steps.unwrap_or(0);
        let lr = job.learning_rate * ((step + 1) as f64 / warmup.max(step + 1) as f64);
        let mut max_gradient = 0.0_f64;
        let mut kl_sum = 0.0;
        let mut clipped = 0.0;
        for _ in 0..if skipped { 0 } else { job.epochs } {
            let pairs = groups.iter().flat_map(|(prompt, rollouts, _, advantages)| {
                rollouts
                    .iter()
                    .zip(advantages)
                    .map(move |pair| (prompt, pair))
            });
            for (prompt, (rollout, advantages)) in pairs {
                let current: Vec<f64> = backend.call(json!({
                    "op": "score", "prompt": prompt, "completion": rollout.tokens
                }))?;
                if current.len() != rollout.old.len() || current.iter().any(|log| !log.is_finite())
                {
                    return Err("invalid policy score response".into());
                }
                let gradient: Vec<_> = current
                    .iter()
                    .zip(&rollout.old)
                    .zip(advantages)
                    .map(|((&now, &old), &advantage)| {
                        clipped += f64::from((now - old).exp_m1().abs() > job.clip);
                        -clipped_policy_gradient(now, old, advantage, job.clip) / tokens
                    })
                    .collect();
                if gradient.iter().any(|value| !value.is_finite()) {
                    return Err("importance sampling produced a non-finite gradient".into());
                }
                kl_sum += backend.call::<f64>(json!({
                    "op": "backward", "gradient": gradient, "kl_scale": job.kl_weight / tokens
                }))?;
            }
            let gradient_norm: f64 = backend.call(json!({"op": "step", "learning_rate": lr}))?;
            max_gradient = max_gradient.max(gradient_norm);
        }
        let observations = tokens * job.epochs as f64;
        let local = [kl_sum / observations, clipped / observations];
        let [kl, clip_fraction] = if world == 1 {
            local
        } else {
            backend.call(json!({"op": "rank_means", "values": local}))?
        };
        if rank == 0 {
            let update = if skipped {
                "update skipped".into()
            } else {
                format!(
                    "kl {kl:.6} clip_fraction {clip_fraction:.3} gradient_norm {max_gradient:.6}"
                )
            };
            println!(
                "step {} reward {mean_reward:.3} tied_fraction {tied_fraction:.3} answer_length {answer_length:.1} \
                 truncated_fraction {truncated_fraction:.3}{} lr {lr:.6e} {update}",
                step + 1,
                if job.teacher.is_some() { format!(" teacher_kl {teacher_kl:.4}") } else { String::new() },
            );
        }
        if let Some(dir) = &job.checkpoint_dir {
            let completed = step + 1;
            if completed % job.checkpoint_every == 0 || completed == job.steps {
                let path = Path::new(dir).join(format!("step-{completed}"));
                let _: () = backend
                    .call(json!({"op": "checkpoint", "path": path, "completed": completed}))?;
            }
        }
    }
    let _: () = backend.call(json!({"op": "save", "path": job.output, "merge": job.merge_lora}))?;
    if rank == 0 {
        println!("saved {}", job.output);
    }
    if let Some(rows) = evaluation {
        evaluate(&job, &rows, &mut backend, job.steps, rank, world)?;
    }
    let _: () = backend.call(json!({"op": "close"}))?;
    if !backend.child.wait()?.success() {
        return Err("training worker failed during shutdown".into());
    }
    Ok(())
}

fn gguf_export(checkpoint: &str, output: &str) -> Result<()> {
    let source = Path::new(checkpoint);
    if !source.join("config.json").is_file() {
        return Err("provide a saved full or merged Hugging Face checkpoint directory".into());
    }
    let converter = std::env::var_os("GRPO_GGUF_CONVERTER")
        .ok_or("set GRPO_GGUF_CONVERTER to llama.cpp convert_hf_to_gguf.py")?;
    let python = std::env::var_os("GRPO_PYTHON").unwrap_or_else(|| "python3".into());
    let reservation = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    drop(reservation);
    let result = (|| -> Result<()> {
        let status = Command::new(python)
            .arg(converter)
            .arg(source)
            .args(["--outfile", output, "--outtype", "f16"])
            .status()?;
        if !status.success() {
            return Err(format!("GGUF converter exited with {status}").into());
        }
        check_gguf(output)?;
        Ok(())
    })();
    if result.is_err() {
        std::fs::remove_file(output)?;
    }
    result
}

fn check_gguf(model: &str) -> Result<()> {
    use std::io::Read;
    let mut magic = [0; 4];
    std::fs::File::open(model)?.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err("expected a GGUF file".into());
    }
    Ok(())
}

fn gguf_rollout(model: &str, prompt: &str, tokens: &str, seed: &str) -> Result<()> {
    check_gguf(model)?;
    if prompt.is_empty() || tokens.parse::<u32>()? == 0 {
        return Err("provide a nonempty prompt and a positive token limit".into());
    }
    let _: u32 = seed.parse()?;
    let executable =
        std::env::var_os("GRPO_LLAMA_COMPLETION").unwrap_or_else(|| "llama-completion".into());
    let status = Command::new(executable)
        .args([
            "--model",
            model,
            "--prompt",
            prompt,
            "--n-predict",
            tokens,
            "--seed",
            seed,
        ])
        .args(["--no-display-prompt", "--no-conversation", "--simple-io"])
        .stdin(Stdio::null())
        .status()?;
    if !status.success() {
        return Err(format!("llama-completion exited with {status}").into());
    }
    Ok(())
}

const USAGE: &str = "Usage:\n  grpo-hf train JOB.json\n  grpo-hf gguf-export CHECKPOINT OUT.gguf\n  grpo-hf gguf-rollout MODEL.gguf PROMPT TOKENS SEED";

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [command, path] if command == "train" => train(path),
        [command, checkpoint, output] if command == "gguf-export" => {
            gguf_export(checkpoint, output)
        }
        [command, model, prompt, tokens, seed] if command == "gguf-rollout" => {
            gguf_rollout(model, prompt, tokens, seed)
        }
        [] => {
            println!("{USAGE}");
            Ok(())
        }
        [arg] if arg == "--help" || arg == "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(verifier: &str, answer: &str, alternates: &[&str]) -> Example {
        serde_json::from_value(json!({
            "prompt": "p", "answer": answer, "alternate_answers": alternates, "verifier": verifier
        }))
        .unwrap()
    }

    #[test]
    fn verifiers_score_answers_and_alternates() {
        for (verifier, answer, alternates, text, accepted) in [
            ("exact", "4", &["four"][..], " four\n", true),
            ("exact", "4", &["four"], "Four", false),
            ("exact", "4", &[], "", false),
            ("integer", "4", &["-7"], " +004 ", true),
            ("integer", "4", &["-7"], "-07", true),
            ("integer", "4", &[], "4.0", false),
            (
                "final_line",
                "Final: 3",
                &["Final: three"],
                "So\nFinal:  three ",
                true,
            ),
            ("final_line", "Final: 3", &[], "3", false),
            ("final_line", "Final: 3", &[], "Final: 4\nFinal: 3", false),
            ("final_line", "Final: 3", &[], "Final: 3\nDone", false),
            ("math", "1/2", &[], "Half of it: \\boxed{0.5}", true),
            ("math", "1/2", &["0.25"], "So the answer is 1/4.", true),
            ("math", "1/2", &[], "\\boxed{0.6}", false),
        ] {
            assert_eq!(
                example(verifier, answer, alternates).accepts(text),
                accepted,
                "{verifier}: {text:?}"
            );
        }
    }

    #[test]
    fn shaping_needs_a_stop_and_favours_short_answers() {
        let rollout = |length: usize, stopped| Rollout {
            tokens: vec![0; length],
            old: vec![0.0; length],
            text: String::new(),
            stopped,
        };
        let rollouts = [
            rollout(2, true),
            rollout(8, true),
            rollout(8, false),
            rollout(4, true),
        ];
        let job = Job {
            max_new_tokens: 8,
            require_stop: true,
            length_penalty: 0.5,
            ..Job::default()
        };
        let mut rewards = [1.0, 1.0, 1.0, 0.0];
        shape(&job, &rollouts, &mut rewards);
        assert_eq!(rewards, [0.875, 0.5, 0.0, 0.0]);
        let mut unshaped = [1.0, 0.0];
        shape(&Job::default(), &rollouts[2..], &mut unshaped);
        assert_eq!(unshaped, [1.0, 0.0]);
    }

    #[test]
    fn rows_without_the_new_fields_need_an_exact_match() {
        let row: Example = serde_json::from_str(r#"{"prompt":"p","answer":" 4 "}"#).unwrap();
        assert!(row.accepts("4\n") && !row.accepts("04"));
    }

    #[test]
    fn answers_must_fit_their_verifier() {
        let path = std::env::temp_dir().join(format!("grpo-verifier-{}", std::process::id()));
        std::fs::write(
            &path,
            r#"{"prompt":"p","answer":"4","alternate_answers":["four"],"verifier":"integer"}"#,
        )
        .unwrap();
        let result = load_examples(path.to_str().unwrap());
        std::fs::remove_file(&path).unwrap();
        assert!(result.err().unwrap().to_string().contains("example 1"));
    }
}
