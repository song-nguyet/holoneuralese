# Burst-correlated packet loss: NTF1 vs grouped NTG1 FEC

Date: 2027-01-01. Script: `benchmarks/ntp_fec_burst_loss.py`. Raw rows:
`benchmarks/ntp_fec_burst_loss_results.jsonl`.

## Question

The grouped `NTG1` packet study (`docs/ntp_fec_grouped.md`) assumed independent
per-packet erasures. Real loss can be bursty, and a lost grouped packet erases
all `G` shards in it. How does grouping compare with individual `NTF1` packets
under correlated packet loss, and how far is the independent binomial
probability from a two-state burst process?

## Model and protocol

At `d=1024`, `M=128`, compressed g3 frames (`552/637 B` at K=16/48), configs
`rs_8_8` and `rs_16_16`, grouping `G in {1,2,4,8}` (`G=1` is individual
`NTF1`; others are `NTG1`):

- Packet loss is a two-state Gilbert-Elliott process: good state loss 0, bad
  state loss 1, stationary bad fraction `p in {0.10, 0.20}`, mean bad-run
  length `L in {1, 4, 8}` packets (`bad->good = 1/L`,
  `good->bad = p*(1/L)/(1-p)`), initial state stationary.
- Probabilities are **exact** via `fec.burst_loss_success_probability(packets,
  tolerance, p, L)` dynamic programming over (state, loss-count), not Monte
  Carlo; this helper is exported top-level and tested in `tests/test_fec.py`.
- Packet loss units are transmitted packets regardless of byte size.
- Recovery succeeds if at least `k` shards survive: lost packets
  `<= floor(m/G)` (all tested configs have G dividing k and m).
- Independent baseline uses exact
  `erasure_recovery_probability(k/G, m/G, p)` (binomial, same mean p).
- Bytes are actual `NTF1`/`NTG1` packet bytes from the grouped study.

## Results (K=48; K=16 is in the JSONL)

| config | G | packets | bytes | independent p=.2 | burst L=4, p=.1 | burst L=8, p=.1 | burst L=4, p=.2 | burst L=8, p=.2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rs_8_8 | 1 (NTF1) | 16 | 1584 | 0.9985 | 0.9649 | 0.9317 | 0.9110 | 0.8542 |
| rs_8_8 | 2 | 8 | 1440 | 0.9896 | 0.9409 | 0.9182 | 0.8730 | 0.8333 |
| rs_8_8 | 4 | 4 | 1360 | 0.9728 | 0.9286 | 0.9136 | 0.8547 | 0.8264 |
| rs_8_8 | 8 | 2 | 1320 | 0.9600 | 0.9250 | 0.9125 | 0.8500 | 0.8250 |
| rs_16_16 | 1 (NTF1) | 32 | 1888 | 1.0000 | 0.9889 | 0.9578 | 0.9574 | 0.8957 |
| rs_16_16 | 2 | 16 | 1600 | 0.9985 | 0.9649 | 0.9317 | 0.9110 | 0.8542 |
| rs_16_16 | 4 | 8 | 1440 | 0.9896 | 0.9409 | 0.9182 | 0.8730 | 0.8333 |
| rs_16_16 | 8 | 4 | 1360 | 0.9728 | 0.9286 | 0.9136 | 0.8547 | 0.8264 |

## Interpretation

- Burst correlation reduces success versus the independent binomial with the
  same mean loss: e.g., `rs_16_16` G=1 at p=.2 L=8 is 0.8957 versus 1.0000
  independent (-10.4 pp); grouping G=8 is 0.8264 versus 0.9728 independent
  (-14.6 pp). Independent-erasure tables overstate reliability for bursty
  links.
- Under burst loss, individual `NTF1` packets are the most reliable per fixed
  `(k,m)` (more, smaller erasure units), while grouping trades that resilience
  for fewer bytes: at K=48 `rs_16_16`, G=1 1888 B / 0.9889 at p=.1,L=4 versus
  G=8 1360 B / 0.9286 (-6.0 pp for 28% fewer bytes). At p=.2,L=8: 1888 B /
  0.8957 versus 1360 B / 0.8264 (-6.9 pp).
- At fixed `(k,m,G)`, burst success is strictly below the independent baseline
  in all tested cells; decreasing G increases resilience and bytes. Choose G
  against measured burst length and loss, not independent-loss tables alone.

## Caveats

Owner-run synthetic exact two-state Markov packet-loss calculations (no Monte
Carlo error), one dimension/codebook/seed, two loads, two configs, three burst
lengths, two mean-loss rates. It is not RF/network trace data, not independent
replication, and treats each packet as an equal loss unit regardless of byte
size; real links may make larger grouped packets more loss-prone or have
different burst structure. See `docs/ntp_fec_grouped.md` for bytes/format and
`docs/ntp_erasure_fec.md` for the independent-erasure baseline. CRC32 is not
authentication; use AEAD for integrity/confidentiality.

## Reproduction

```sh
PYTHONPATH=src python benchmarks/ntp_fec_burst_loss.py
```
