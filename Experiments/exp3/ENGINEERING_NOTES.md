# Experiment engineering checks

All152 existing/new tests pass. The first runtime check caught a device mismatch in an audit-only shadow: production Tracking MPPI samples on CPU while WM inference uses CUDA. Passing planner.device to a shadow changes RNG state format. clone_for now inherits the actual sampler device, with a regression test covering a CUDA model and CPU sampler. Production planner/sampling code was not edited.

The failed engineering attempt and old result trees were removed before the retained-planner retest. The valid formal queue is logs/exp3/cross_space_20261130. The pre-registered map lists were retained exactly; the engineering fix did not select replacement maps.

The real risk origin scene7153627/step67 passed both full-policy prefix replay and actual-action prefix plus captured functional history/RNG restoration. Regenerated source action, reference and private sampler state are checked before every candidate intervention. Pure lane-geometry caches depend on newly allocated map object IDs, so they are rebuilt; functional controller history is restored and compared.

Online intervals exclude the diagnostic planner: a separate same-state/common-RNG shadow captures candidates after the real plan and must reproduce its action. Offline WM audits preserve all global RNG streams and use the same latent plus feedback-applied controls. No network is trained.

An initial audit template sentence about not consuming held-out data after a failed hybrid gate was clarified BEFORE any candidate labels/test outcomes: stop hybrid tuning and lock P0, then finish the pre-registered held-out negative/mechanism comparison. This matches executable config and does not authorize tuning on held-out results.
