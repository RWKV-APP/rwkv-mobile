## CPU verification experiment

Build the pinned static llama.cpp backend with `-DRWKV_MOBILE_CPU_PAIR=ON`. The option is off in normal builds. Apple Metal, Palm and the Android NPU backends do not use it.

On a CPU-only RWKV7 model, set `RWKV_SPEC_MODE=cache` to consult a matching sibling checkpoint and repeated prompt sequences. Clear the variable to disable proposals. With `RWKV_SPEC_MODE=auto`, set `RWKV_SPEC_DRAFT` to a local compatible G1d 0.1B Q8_0 GGUF with the same vocabulary. The draft runs synchronously within the target thread budget, with at most four workers. First use includes its load time. No model is downloaded by the engine.

The target sampler decides every token. By default on x86-64 Windows and Linux the engine can verify up to three positions in one pass. After the current token, it can propose up to two tokens from a matching transcript or from the draft model. A second neural guess requires a lead of at least one logit over the runner-up. Set `RWKV_SPEC_DEPTH=2` to limit verification to the current position and one guess. Android always uses this shorter verification path.

An additional opt-in experiment, RWKV_SPEC_DEPTH=4, is limited to the tested 32-layer, width-2560 RWKV7 Q4_K_M vocabulary of 65536 on x86 with AVX-VNNI and the pinned Q4_K repacker. Other x86 builds use at most three positions. The fourth position uses a packed activation block but adds integer products across the entire block before scaling. A graph built with four inputs is only eligible while verification is active. Normal prefill keeps its original matrix operations.

Each pass saves the intermediate recurrent states and token shifts. A mismatch or cancellation keeps only the confirmed prefix. The draft has one recurrent slot and a separate snapshot. A rejected guess restores that slot or replays a short committed suffix if the snapshot is unavailable. The target state is never replaced with draft state.

The Q4_K and Q6_K kernels share weight unpacking across positions. Q8_K here refers to temporary activations. The SIMD conversion preserves the scalar rounding, sign of the first absolute maximum and block correction sums. The on-disk main and draft weights are unchanged. The x86 path keeps the ordered dot products used for individual tokens. ARM dot-product instructions require ASIMDDP at runtime.

Evaluate new prompts, follow-ups, and regenerations separately. Check token sequences, answers and subsequent turns, including a missing draft and cancellation. Report the total observed generation intervals divided by their elapsed time. A hit can require almost no additional evaluation, so instantaneous token rates are misleading.

The experimental debug counter SPEC25 records offers, acceptances, rollbacks and timing. "prior" counts proposals from the matching checkpoint. The remaining fields count three-position passes, second neural guesses, draft replays draft restores and four-position passes. These counters are not measures of model accuracy or general speed-up.
