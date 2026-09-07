# Независимый CPU review normal reflection

Проверены `src/normal_reflection.py`, opt-in интеграция `--normal-flip` в
`finetune_dinov2.py`, три unit-теста. Исходный код автора не изменён.

96 случайных train objects (seed20260906), все576 исходных views512×512:
150,994,944 пикселя. Test PNG не открывались. Фон по mask min(RGB)>=245
занимает76.1754% (115,021,034 пикселя). Старое безусловное255-R меняет
все фоновые пиксели, в том числе114,686,722 чисто белых в cyan. Новый flip
не изменил ни одного background pixel после пространственного отражения.
Foreground occupancy mask полностью сохранён; два последовательных forced
flip восстановили каждый исходный пиксель. uint8 range0..255, исходный
тензор не изменён. Подробные счётчики/IDs: `single19_normal_flip_audit.json`.

Интеграция корректна: flip стоит перед resize/float normalization; shaded
cache запрещён; flag включается только для training dataset. Новый transform
выдаёт finite float3×64×64 в ожидаемом нормализованном диапазоне. Backward
через пробный Conv2d/GELU/pooling/linear дал finite nonmissing gradients
всех параметров на CPU. Input gradient для uint8 не определён и не нужен:
это входная аугментация, encoder получает обычный float tensor. Torch GPU не
использовался. Три теста `unittest discover -s tests -p test_normal_reflection.py`
успешны; pytest в локальном venv отсутствует.

## Конвенция координат и пределы вывода

Decoded RGB/127.5-1 у foreground даёт z>0 для99.990–99.998% пикселей
каждого из шести views; медианная длина sampled normal0.99983. Это согласуется
с normals в camera/view coordinates и поддерживает инверсию screen-horizontal
normal component. Однако renderer/camera convention не найден и не проверен;
нельзя утверждать, что red всегда точно соответствует screen-x. Каналы на
краях смешаны с белым фоном: sampled norm range0.153..1.684. Независимый flip
каждого view также не является доказанным пере-рендером одного отражённого
3D объекта. Держать флаг opt-in, принимать по matched validation.

Важное различие: существующий `cache_transform` SigLIP/DINO fine-tune вообще
не использовал старый flip. Новый флаг добавляет аугментацию к no-flip baseline;
это не исправление cyan-багa внутри действовавшего SigLIP fine-tune. Старый
безусловный flip существует в `src/data.py:build_transform` и normalized TTA.
Не менять существующий inference/TTA задним числом без повторной проверки.

## Предложения автору

Блокирующих ошибок для ограниченного opt-in эксперимента не найдено.
Полезно добавить unit-тест полной цепочки cache_transform и явное подтверждение
train-only/validation-off. Заявления об occupancy/involution ограничивать
данными: для произвольного uint8 RGB, например(0,250,250), новый цвет
(255,250,250) меняет threshold foreground на background, и повторный flip
не восстанавливает исходный пиксель. В исследованных150.99M пикселях такого
не было; это не blocker для нормалей, но не универсальная гарантия класса.

Сохранение фона подтверждено точно; улучшение F1 и физическая корректность
координат пока не подтверждены. Следующий обоснованный шаг — matched
no-flip vs foreground-normal-flip с одинаковым initialization, epochs и split.
