# shepherd
sdim's large-scale study tool: qudit error-correction experiments built, sampled with `sdim.dem`,
decoded in parallel, and turned into threshold plots, with resumable results files.

shepherd is documented in the [shepherd section of sdim's README](https://github.com/events555/sdim#shepherd-large-scale-studies).
Further topics (biased noise, decoders at large q, rare events) are in [docs/shepherd.md](https://github.com/events555/sdim/blob/main/docs/shepherd.md).
Quick start, from the root of the sdim repository:

```bash
pip install -e .                    # sdim
pip install -e "./shepherd[plot]"   # shepherd
shepherd list                       # built-in studies
```

For rare logical errors, `collect(..., sampling="fault_count")` samples each task by the number of
mechanisms that fire and records per-k statistics in the results file. The `genie` decoder, which
never fails, tests the pipeline, and `shepherd.debug.failed_shots` lists the fired mechanisms of the
shots a decoder gets wrong. See [Rare events](https://github.com/events555/sdim/blob/main/docs/shepherd.md#rare-events-fault-count-sampling-the-genie-and-failed-shots).

A task whose circuit has `T` or `T_INV` gates is sampled exactly by `sdim.magic` and decoded on its
first-order model, optionally with `correction="exact"`. Fault-count sampling, the `genie` and
`failed_shots` are refused for it. See [Non-Clifford circuits](https://github.com/events555/sdim/blob/main/docs/t-gates.md) and
[Circuits with T gates](https://github.com/events555/sdim/blob/main/docs/shepherd.md#circuits-with-t-gates).
