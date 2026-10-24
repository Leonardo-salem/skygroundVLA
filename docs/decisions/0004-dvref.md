# 0004 DVRef, the aerial RGB-thermal grounding set

Context: no aerial RGB-thermal grounding benchmark exists, and D2 has to show whether thermal helps a language-driven
drone model at night. DroneVehicle has aligned aerial RGB-infrared pairs with vehicle boxes but no sentences; hand
writing tens of thousands is out of reach.

Decision: generate the expressions from the labels (`skyground_vla/data/dvref.py`). Targets come from the infrared
labels, which keep the vehicles RGB does not show in the dark; RGB and infrared line up within a few pixels, so one
box set serves both images. Each expression's target set is computed from its own definition (only object of a
class, all of a class, class in an image half or quadrant, extreme, closest to a unique landmark, no target), with
margins against near-ties, sizes from the oriented polygons (not the axis-aligned boxes), and no colour words. Splits are DroneVehicle's official ones, minus val / test images that
nearly duplicate a train image. Illumination groups come from RGB brightness: night < 40, lit night 40-100, day
>= 100. 200 expressions are checked by hand.

Consequences: the language is template-like and narrower than human writing, so DVRef measures grounding on
position, size, class and relations, not open vocabulary; vehicle classes only. Expressions are exact by
construction with respect to the labels, so label errors are the main source of wrong targets. Changing a template
or a margin changes the set: results are tied to the generator's commit.

Hand check (#36, 200 expressions, stratified by illumination): 177 correct, 20 limited by the labels (unlabelled
vehicles cut by the image edge, the dataset's truck / freight car and van / car split, two mislabels), 3 generator
flaws (size from axis-aligned boxes), fixed in #47. The label limits touch every model equally.
