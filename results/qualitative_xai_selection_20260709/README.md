# Qualitative XAI Selection - 2026-07-09

Generated candidates for Figure-style qualitative comparison.

- `candidates/`: all generated candidate images.
- `contact_sheets/`: quick visual sheets for selecting examples.
- `selected/`: selected representative rows plus `selected_manifest.csv`.
- `composite/qualitative_xai_selected_grid.png`: assembled figure-style grid.

Selection criterion: clear original/mask, nonblank heatmaps, and for positive rows SHAM IoU is preferred when it improves over or is close to Grad-CAM. Pituitary is retained as a difficult representative case.
