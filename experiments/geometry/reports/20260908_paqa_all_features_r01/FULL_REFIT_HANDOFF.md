# Fixed PAQA LR full-refit handoff

No refitting performed in this extraction task. Reuse exact feature order: embedding512 followed by scores6, float32. Preserve all 11 heads because quality consistency uses the ten defect probabilities even when only the final binary quality is replaced.

The confirmed head recipe is sklearn StandardScaler followed by one LogisticRegression per canonical target, C=.1, class_weight='balanced', solver='liblinear', max_iter=1000, random_state=42. The known-screen reconstruction was exact under sklearn1.9.0. For OOF, fit each scaler and all11 heads only on that fold's training rows; transform held rows without refitting. For final authorized full refit, scaler and heads fit all8964 training rows only; test669 receives transform/predict only. Training-fitted feature scaling is distinct from OOF-only calibration/quality consistency; no test-based thresholds or calibration.

Full-data trained probabilities can shift from the1553-trained screen head. Therefore do not treat inherited screen thresholds as validated for a refit; parent owns fixed OOF calibration protocol and final selection. Positive screen/fold0 evidence is not automatic leaderboard improvement. Match train/test IDs explicitly to emitted item_id; cache train order is geometry_all order and test order is data/test.csv order.
