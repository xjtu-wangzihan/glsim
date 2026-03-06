# CHAIR Class Attributes

This document explains the meaning of each attribute in the CHAIR class defined in `util/chair.py`.

## Attributes

- `coco_path`
  - COCO annotation directory path used to load `instances_*2014.json` and `captions_*2014.json`.

- `imid_to_objects`
  - Mapping from `image_id` to the set of ground-truth objects for that image.
  - Built by combining segmentation annotations and caption annotations.

- `mscoco_objects`
  - Flat list of all MSCOCO object names and their synonyms.
  - Used to filter caption tokens to only valid COCO object words.

- `inverse_synonym_dict`
  - Dictionary that maps any synonym to its canonical MSCOCO object name.
  - Example: `bike` -> `bicycle`.

- `double_word_dict`
  - Dictionary for normalizing multi-word object phrases into a single canonical token.
  - Example: `traffic light`, `cell phone`, `toilet seat`.

- `caps`
  - List of generated captions loaded from the evaluation `cap_file`.
  - Present after calling `compute_chair()` or `_load_generated_captions_into_evaluator()`.

- `eval_imids`
  - List of `image_id` values aligned with `caps`.
  - Present after calling `compute_chair()` or `_load_generated_captions_into_evaluator()`.
