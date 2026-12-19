import numpy as np
import torch
import timesfm

print("Loading Google TimesFM 2.5...")

torch.set_num_threads(2)

model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
    "google/timesfm-2.5-200m-pytorch"
)

model.compile(
    timesfm.ForecastConfig(
        max_context=512,
        max_horizon=32,
        normalize_inputs=True,
        per_core_batch_size=1,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        infer_is_positive=True,
        fix_quantile_crossing=True,
    )
)

history = np.array([
    100, 105, 110, 108, 115, 120, 125,
    122, 130, 135, 140, 138, 145, 150,
    155, 152, 160, 165, 170, 168, 175,
    180, 185, 182, 190, 195, 200, 205
], dtype=np.float32)

print("\nHistorical data:", len(history), "observations")
print("Predicting next 5 values...")

forecast, quantiles = model.forecast(
    horizon=5,
    inputs=[history]
)

print("\n========== TIMESFM PREDICTION ==========")

for i, value in enumerate(forecast[0], 1):
    print(
        f"Future step {i}: {value:.2f} "
        f"(80% range: {quantiles[0, i-1, 1]:.2f}"
        f" - {quantiles[0, i-1, 9]:.2f})"
    )

print("\nTimesFM forecasting test completed!")
