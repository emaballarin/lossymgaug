# Test notes

- 27/11/2026 — `tests/test_lowres.py::test_operators_first_built_under_inference_mode_still_support_autograd` relies on its (19, 17) shape being unused elsewhere to get a cold operator cache; a new test using that shape and scale would make it pass vacuously. Suggest: clear the cache in a fixture or assert the key is absent first. `ws:test-gate`
- 27/11/2026 — `tests/test_lowres.py::test_scale_draws_vary_and_stay_in_range` cannot tell a float64 draw from a float32 one (the clamp to the range masks it); it guards range and variation only. Suggest: accept as is, or test the narrow range without the clamp. `ws:test-gate`
- 27/11/2026 — `tests/test_lowres.py::test_output_is_torchvision_resize_of_the_low_resolution_image` uses the same `D` as the implementation, so it guards the upscale side and the size rounding only; `D` itself is owned by the orthogonality test. Suggest: keep, consider merging during a `/ws:test-audit`. `ws:test-gate`
