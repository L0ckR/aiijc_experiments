# Проверка новизны пулинга шести видов

Предпосылка «FrozenViewHead использует только fixed mean/max/std» неверна. В `src/frozen_view_head.py` уже есть обучаемая `attention: Linear(width,11)` с softmax по шести видам и class-specific weighted pooling; её logits прибавляются к global mean/max/std голове. Проекция каждого вида нелинейная и обучаемая. Поэтому обычный attention/DeepSets probe не является новой веткой.

| Уже проверенный механизм | Candidate seed42/43 | Control seed42/43 |
|---|---:|---:|
| SigLIP label-query cross-attention, 11 queries, 6 view + geometry tokens |13.048542 /13.265242|13.625639 /13.546130 (исторический head reference)|
| SigLIP один cross-view Transformer block |13.537192 /13.726442|13.782449 /13.760507|
| SigLIP ordered concatenation |13.546025 /13.654308|13.782449 /13.760507|
| DINO обучаемые zero-init позиции шести видов |13.356630 /13.144559|13.355561 /13.190331|
| SigLIP42 view-view cosine/norm features |13.647337 /13.478850|13.624986 /13.444315|

Query-head manifest содержит те же1553/500/1021 IDs,8epochs,seeds42/43, cached SigLIP6×2304; metric_loss=false. Значит, это не контроль нового metric objective, но сам механизм обучаемого view/query pooling уже тестировался. Cross-view/ordered/position результаты имеют собственные протоколы; их абсолютные scores нельзя смешивать с текущим metric BCE gate.

Поиск `bilinear|second.order|covariance|covar|outer.product|gram.matrix|tensor.sketch` не нашёл обучаемой cross-channel covariance головы. Найдены только geometric covariance statistics и фиксированные view-view cosine similarities. Поэтому новая ограниченная проверка — explicit rank16 off-diagonal covariance между обучаемыми каналами по шести видам:120 взаимодействий, LayerNorm и11-output residual. Это иной inductive bias на тех же входах, а не новая информация и не доказательство преимущества.

Источники: src/frozen_view_head.py; src/view_relations.py; reports/siglip_query_head/{manifest,results}.json; reports/fast_idea_validation.md (позиции, cross-view, ordered, relations, query-head). Новый gate: reports/single19_view_pool; superseded ранняя попытка с нулевым входом, но обучаемым residual bias сохранена в reports/single19_view_pool_superseded_control и не используется для выводов.
