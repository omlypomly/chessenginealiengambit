fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] => alien::uci::run(),
        ["bench"] => alien::uci::bench(),
        ["datagen", out, seconds, threads, seed] => alien::datagen::run(
            out,
            seconds.parse().expect("seconds must be a number"),
            threads.parse().expect("threads must be a number"),
            seed.parse().expect("seed must be a number"),
        ),
        ["train", out, epochs, threads, ref files @ ..] if !files.is_empty() => alien::train::run(
            out,
            epochs.parse().expect("epochs must be a number"),
            threads.parse().expect("threads must be a number"),
            files,
        ),
        _ => {
            eprintln!("usage: alien [bench | datagen OUT_PREFIX SECONDS THREADS SEED | train OUT_FILE EPOCHS THREADS SAMPLES...]");
            std::process::exit(2);
        }
    }
}
