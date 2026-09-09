# Mask serialization parity

The resource NPZ stores `slot_valid` as bool; the lean full-render NPZ stores identical binary values as uint8. `np.array_equal` in the frozen encoder checks shape and values, not identical dtype or file bytes. Both classifier arms convert these masks to bool. Continuous centroid/size/area metadata remain float64. This is a disclosed serialization difference with identical mask semantics, not a numerical feature change. No pinned source/config/audit artifact was edited.
