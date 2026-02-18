use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct RawRow {
    pub perp_mark: f64,
    pub spot_buy: f64,
    pub spot_sell: f64,
    pub perp_spread: f64,
    pub impact_bps: f64,
    pub funding_rate_8h: f64,
    pub pyth_conf: f64,
    pub hour_of_day: f64,
    pub day_of_week: f64,
}

#[derive(Debug, Clone)]
pub struct FeatureRow {
    pub values: [f64; 15],
    pub regime: [f64; 8],
}

pub fn compute_row(raw: RawRow, basis_history: &[f64], spot_spread_hist: &[f64]) -> FeatureRow {
    let spot_mid = (raw.spot_buy + raw.spot_sell) / 2.0;
    let basis_bps = (raw.perp_mark - spot_mid) / raw.perp_mark * 10_000.0;
    let perp_spread_bps = raw.perp_spread / raw.perp_mark * 10_000.0;
    let spot_spread_bps = (raw.spot_buy - raw.spot_sell) / spot_mid * 10_000.0;
    let pyth_conf_bps = raw.pyth_conf / raw.perp_mark * 10_000.0;

    let ma = |n: usize| -> f64 {
        let tail = if basis_history.len() >= n { &basis_history[basis_history.len() - n..] } else { basis_history };
        if tail.is_empty() { basis_bps } else { tail.iter().sum::<f64>() / tail.len() as f64 }
    };
    let std = |n: usize, mu: f64| -> f64 {
        let tail = if basis_history.len() >= n { &basis_history[basis_history.len() - n..] } else { basis_history };
        if tail.len() < 2 { 0.0 } else {
            let v = tail.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / tail.len() as f64;
            v.sqrt()
        }
    };

    let basis_ma_20 = ma(20);
    let basis_ma_50 = ma(50);
    let basis_ma_100 = ma(100);
    let basis_std_20 = std(20, basis_ma_20);
    let basis_std_50 = std(50, basis_ma_50);
    let basis_momentum_10 = basis_bps - basis_history.iter().rev().nth(9).copied().unwrap_or(basis_bps);
    let basis_momentum_20 = basis_bps - basis_history.iter().rev().nth(19).copied().unwrap_or(basis_bps);
    let log_return = 0.0;
    let volatility_20 = basis_std_20;

    let spread_delta = if spot_spread_hist.len() >= 10 {
        (spot_spread_bps - spot_spread_hist[spot_spread_hist.len() - 10]).abs()
    } else {
        0.0
    };

    let hour_sin = (2.0 * PI * raw.hour_of_day / 24.0).sin();
    let hour_cos = (2.0 * PI * raw.hour_of_day / 24.0).cos();
    let day_sin = (2.0 * PI * raw.day_of_week / 7.0).sin();
    let day_cos = (2.0 * PI * raw.day_of_week / 7.0).cos();

    FeatureRow {
        values: [
            basis_bps,
            basis_ma_20,
            basis_ma_50,
            basis_ma_100,
            basis_std_20,
            basis_std_50,
            basis_momentum_10,
            basis_momentum_20,
            perp_spread_bps,
            spot_spread_bps,
            raw.impact_bps,
            raw.funding_rate_8h,
            pyth_conf_bps,
            log_return,
            volatility_20,
        ],
        regime: [
            0.5,
            0.5,
            (raw.funding_rate_8h * 760.0).tanh(),
            spread_delta,
            hour_sin,
            hour_cos,
            day_sin,
            day_cos,
        ],
    }
}
