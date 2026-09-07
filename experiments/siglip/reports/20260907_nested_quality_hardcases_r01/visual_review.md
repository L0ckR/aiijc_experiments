# Qualitative review of extreme inner-OOF disagreements

Four original training contact sheets were visually inspected after mining was fixed. They were selected by the most extreme teacher probabilities within the two official quality classes. This is a deliberately selected case review, not an estimate of annotation-error prevalence. Training labels and the running experiment were not changed.

| item_id | Official labels | Teacher p(good) | Visual observation |
|---|---|---:|---|
| `54b215b9-5749-4b30-9968-98da0b90262e` | good, no defects | .00005010 | A coherent decorative composition on a base, with several raised inscriptions and geometric forms. Literal text-presence rules conflict with the good label; decorative text may be treated differently from an abstract text-only scene. |
| `8157868a-0e6f-45b3-b65a-aa6c178e8cf1` | good, no defects | .00005131 | Butterfly with broad thin wings and a small central body. Planarity/thinness is visually apparent but may be appropriate for the object. |
| `fa83b228-46e9-4822-aa1a-6c372add36bf` | lowpoly | .9998741 | Radial holder with curved arms; normal maps appear smooth over much of the curved surface. Faceting of the silhouette and actual geometry require separate checking; smooth normal shading is not proof of sufficient geometric detail. |
| `95c5afb7-b1fc-4511-bce3-534ea4e0fd37` | lowpoly, noisy, open | .99938715 | Dagger-like object, mostly smooth-looking in normal renders, with fine irregularities around the grip in one silhouette. Full mesh inspection is needed to assess the official defects. |

The image for an ID is `data/AIC_data/train/<item_id>.png`. No object was relabelled. These examples support testing semantic context and actual geometry alongside proxy signals. They do not prove annotation mistakes or justify removing all strongly disagreed examples; some are valid difficult examples, while others may be ambiguous labels.
