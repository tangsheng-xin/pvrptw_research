# algorithms/ — algorithm implementation and dataset preprocessing only

| path | content |
|---|---|
| `core/model.py` | variables, smooth violation function, capped-simplex projection, loss terms, hard residuals |
| `core/optimizer.py` | batched projected Adam with per-candidate state, schedules, initialisation families, `BASE_CONFIG` |
| `core/decode.py` | decoding to discrete solutions, bounded repair, improvement, discrete baselines' construction |
| `core/validate.py` | exact discrete evaluation / validation, solution JSON (same schema as Algorithm 1) |
| `core/scheduler.py` | asynchronous deadline-aware batching of trials, decode/repair process pool |
| `preprocessing/instance.py` | Cordeau format → tensors (`load_cordeau`), synthetic instances with planted feasible schedules |
