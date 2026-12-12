use std::time::Instant;
use holoneuralese_rs::{bind, cosine, unbind, unitary_vector};

fn main() {
    let dim = 2048_usize;
    let iters = 1_000_usize;
    let r = unitary_vector(dim, 42);
    let x = unitary_vector(dim, 99);

    let t0 = Instant::now();
    let mut acc = 0.0_f64;
    for _ in 0..iters {
        let b = bind(&r, &x);
        let u = unbind(&r, &b);
        acc += u[0];
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    let rec = unbind(&r, &bind(&r, &x));
    let fid = cosine(&rec, &x);

    println!(
        "{{\"dim\": {}, \"bind_unbind_latency_us\": {:.2}, \"throughput_ops_per_sec\": {:.0}, \"self_inverse_cosine\": {:.12}, \"guard\": {:.4}}}",
        dim,
        elapsed_us,
        1e6 / elapsed_us,
        fid,
        acc
    );
}
