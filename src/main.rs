use rust_grpo::{Config, Mode, Trainer};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mode = match args.next().as_deref() {
        None | Some("full") => Mode::Full,
        Some("lora") => Mode::Lora {
            rank: 2,
            alpha: 2.0,
        },
        Some("--help" | "-h") => {
            println!("Usage: rust-grpo [full|lora] [steps]");
            return Ok(());
        }
        _ => return Err("expected mode 'full' or 'lora'".into()),
    };
    let steps = args
        .next()
        .map(|arg| arg.parse::<usize>())
        .transpose()?
        .unwrap_or(150);
    if steps == 0 || args.next().is_some() {
        return Err("expected a positive step count and no extra arguments".into());
    }
    let mut trainer = Trainer::new(4, 16, mode, Config::default(), 42)?;
    let success = |trainer: &Trainer| -> Result<f64, rust_grpo::Error> {
        Ok(trainer.probabilities(&[0])?[1] * trainer.probabilities(&[0, 1])?[2])
    };
    println!(
        "{mode:?} initial target probability {:.4}",
        success(&trainer)?
    );
    for step in 1..=steps {
        let metrics =
            trainer.train_step(&[&[0]], |_, completion| f64::from(completion == [1, 2]))?;
        if step % 25 == 0 || step == steps {
            println!(
                "step {step:>3}  mean reward {:.3}  target probability {:.4}",
                metrics.mean_reward,
                success(&trainer)?
            );
        }
    }
    Ok(())
}
