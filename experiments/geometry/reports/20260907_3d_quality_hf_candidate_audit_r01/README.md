# Выбор модели, обученной оценивать 3D-объекты

Первый кандидат — **JiHyuk-Byun/3D-PAQA-evaluator**, PointTransformerV3 с 38,859,622 параметрами. Публичный FP32 checkpoint реально присутствует на Hugging Face: 155,466,996 байт, revision `ca2df252ff6e9d67d99c4b72fd6185dae8df8da4`. [Оригинальная карточка](https://huggingface.co/JiHyuk-Byun/3D-PAQA-evaluator).

Он обучен на 216,540 Objaverse-объектах оценивать geometry, texture, material, plausibility, artifact, preference. Это шесть регрессионных оценок, а не наши десять дефектов. Обучающие цели — оценки Qwen2-VL-72B, согласованные с человеческими предпочтениями через 100 опорных объектов; их нельзя описывать как 216 тысяч независимых человеческих оценок. Собственный SROCC авторов не является конкурсным score.

## Проверенные альтернативы

| Модель | Роль | Ограничение |
|---|---|---|
| 3D-PAQA Evaluator | Первый специализированный prior качества и артефактов | Нужен перенос на наши labels; только геометрические входы без текстуры |
| [PointLLM-R-7B](https://huggingface.co/QileXu/PointLLM-R-7B) | VLM, действительно дообученная на 3D point-cloud QA | Семантика объектов, не наши дефекты; 27 GB FP32 weights и старый отдельный runtime |
| [LFM2.5-VL-3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B) | Выбранная свежая общая VLM для будущего сравнения | Не 3D-specialist; отдельная Liquid license, не Apache; inference не запускался |
| [MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6) | Более маленькая общая VLM, 1.3B параметров | Не обучена непосредственно на наших дефектах |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Малый новый Qwen comparator | Общий VLM, не новый 3D prior |

LFM2.5-VL-3B выпущен [12 августа 2026](https://www.liquid.ai/blog/lfm2-5-vl-3b), Qwen3.5 small — [2 марта 2026](https://github.com/QwenLM/Qwen3.8#news). Даты создания HF-репозитория в results.json отдельно помечены: они не доказывают дату публичного релиза. Gemma4 E2B имеет 2.3B effective, но 5.1B суммарных параметров, поэтому по имени нельзя считать её 2B по памяти.

## Совместимость 3D-PAQA

Наши NPZ содержат vertices и faces. Понадобятся surface sampling и face normals. Фиксированный порядок 11 входных каналов: XYZ, RGB, normal, metallic, roughness. Опубликованный sampler для отсутствующих текстур задаёт RGB=255, для отсутствующих материалов — **metallic=1 и roughness=1**. На следующем шаге цвет превращается в +1; материал при исходном максимуме <=1 остаётся без изменения.

[Официальный preprocessing v1.0](https://github.com/JiHyuk-Byun/3D-PAQA/blob/5d0e3473517051f9d67f7b3326ef3268fe53c030/qt/data/utils.py) центрирует точки по centroid и делит на максимальный радиус. Затем [dataset](https://github.com/JiHyuk-Byun/3D-PAQA/blob/5d0e3473517051f9d67f7b3326ef3268fe53c030/qt/data/objaverse.py) выполняет FNV voxelization grid=0.02. Надо сохранять дефекты геометрии: автоматический repair меша до модели способен удалить нужный сигнал. Вырожденные/нечисловые входы должны получать явный статус, а не молча исчезать из оценки.

В текущем окружении нет spconv, torch-scatter и других зависимостей PTv3; для запуска потребуется отдельное окружение. Проверены публичные metadata пяти моделей и сохранён исходный контракт выбранной модели. **Веса не скачивались, inference/обучение не запускались, прирост score не измерен.**

## Следующий опыт

1. В отдельном resource run: строгая загрузка checkpoint и 16 train-объектов, контроль finite outputs, повторяемости, времени и памяти; не использовать validation для выбора preprocessing.
2. Замороженные четыре геометрически релевантных score и pooled 512-vector проверить как признаки для quality и дефектов. Texture/material outputs с константными входами не трактовать как информацию о реальных материалах.
3. Сопоставить с geometry-only и сильным SigLIP на фиксированных train/calibration/screen; обновить все параметры head/калибровки на разрешённой обучающей части. При сигнале проверить перенос к production с сохранением quality отдельно от defect-only экспериментов. Проверить доступный overlap источников Objaverse перед заявлениями о независимости.

## Происхождение файлов

`upstream_contract/` содержит неизменённые README, config, inference_example.py, mesh2pc.py автора **JiHyuk Byun**, скопированные из закреплённого revision [3D-PAQA-evaluator](https://huggingface.co/JiHyuk-Byun/3D-PAQA-evaluator/tree/ca2df252ff6e9d67d99c4b72fd6185dae8df8da4) для воспроизведения контракта. Лицензия автора: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SHA256 сохранены в results.json. Исходный inference_example/config упоминают старое имя QT; актуальная карточка связывает их с 3D-PAQA tag v1.0.
