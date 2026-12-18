# Compact trees on TabReD

Local design fixed before fitting. Use both Yandex order-duration tasks with
the public default splits and log-minute RMSE. No test-score tuning. Report
all arms for seeds 0, 1 and 2. Count seeds as repetitions, never extra tasks.

1. Train one 400-tree depth-8 CatBoost (learning rate 0.10) and a larger
   1,600-tree depth-8 CatBoost (0.035) per seed. Fixed CPU budget of eight
   training threads. Use the benchmark's numeric, binary and integer-coded
   category columns, with missing numeric values filled by training medians.
   The larger fit is a same-host cost control. Neither is an exact replication
   of Yandex's tuned ensemble.
2. Fit the default regression adapter and its global-only ablation to the
   final 8,192 validation observations in 256-row batches with 1,024 memory
   slots. Freeze through the test week. Also run a separate online variant
   updating at hourly boundaries after a conservative 24-hour cohort delay,
   using stored forecasts. No feedback comparison against published static
   scores. Delay is simulated, not a logged label-release time.
3. Compare each adapter to the exact underlying tree and global-only mixer.
   Measure elapsed fit, initialization and replay time, serialized tree size
   and tree count. Compare static scores with the best five-member ensembles
   in the original TabReD repository (Cooking Time MLP-PLR 0.480641,
   Delivery ETA CatBoost 0.546077). Use 1% relative RMSE as a screening
   tolerance and at least 2x lower measured fit cost vs the larger local fit.
   Report total cost with prediction too. A cheap tree already meeting a
   threshold is not evidence for adding an adapter.
4. Require a positive paired 95% lower bound on both tasks to call an
   adapter improvement. Resample days jointly across arms and seeds, 10,000
   draws, RNG 42. A single test week makes these intervals descriptive.
   Report proximity to the original published leaders separately from
   comparisons to more recent methods.
