# 0002 One sample schema

Context: datasets differ (one target per sentence or several or none; RGB only or RGB and thermal), and more sensors
will be added.

Decision: every loader returns `{"dataset", "split", "sensors": {name: image path}, "expr", "targets": [boxes in
original pixels], ...metadata}`. An empty `targets` list means nothing matches.

Consequences: prompts, inference and metrics are written once against this schema; a new sensor is a new key, a new
dataset a new loader. Datasets with one target per sentence use a list of one box.
