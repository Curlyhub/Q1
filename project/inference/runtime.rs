/// Runtime placeholder for Candle-based model loading and Monte Carlo inference.
///
/// Production implementation should:
/// 1) Build 15 feature + 8 regime vectors exactly matching Python.
/// 2) Load selected architecture checkpoint.
/// 3) Draw N=1000 samples from p(Δ|c_t).
/// 4) Integrate probabilities against ±threshold_bps.
fn main() {
    println!("runtime scaffold ready");
}
