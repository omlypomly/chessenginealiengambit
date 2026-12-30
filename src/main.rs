fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "bench") {
        alien::uci::bench();
    } else {
        alien::uci::run();
    }
}
