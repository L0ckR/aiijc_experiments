from __future__ import annotations

import argparse, base64, io, json, sys, textwrap
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from src.config import ARTEFACT_COLUMNS
from src.paths import resolve_data_root
from scripts.experiment_paths import model_default, model_path

BG, FG, ACCENT, MINT, MUTED = "#0b1020", "#f8fafc", "#818cf8", "#2dd4bf", "#a7b0c0"
ROOT = Path(__file__).resolve().parents[1]


def canvas(title: str, number: int):
    fig = plt.figure(figsize=(13.333, 7.5), facecolor=BG); ax = fig.add_axes((0, 0, 1, 1)); ax.set_axis_off()
    ax.text(.06, .91, title, color=FG, size=25, weight="bold", va="top")
    ax.plot([.06, .94], [.86, .86], color=ACCENT, lw=2); ax.text(.94, .035, str(number), color=MUTED, ha="right", size=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    return fig, ax


def bullets(ax, items, x=.08, y=.78, width=75, size=17, gap=.105):
    for i, item in enumerate(items):
        ax.text(x, y - i * gap, "• " + "\n  ".join(textwrap.wrap(item, width)), color=FG, size=size, va="top", linespacing=1.35)


def load_metric(path: Path):
    if not path.exists(): return None
    return json.loads(path.read_text(encoding="utf-8")).get("oof_metrics")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data"); p.add_argument("--models", default=model_default("models"))
    p.add_argument("--out", default="presentation.pdf"); p.add_argument("--leaderboard", default="not verified")
    args = p.parse_args(); root, models = resolve_data_root(args.data), model_path(args.models)
    labels = pd.read_csv(root / "train.csv"); counts = labels[ARTEFACT_COLUMNS].sum().sort_values(ascending=False)
    with PdfPages(args.out) as pdf:
        fig, ax = canvas("3D Mesh Quality Control", 1)
        ax.text(.06, .66, "Multi-view + topology ensemble", color=ACCENT, size=32, weight="bold")
        ax.text(.06, .53, "Обнаружение 10 дефектов и качества мешей", color=FG, size=20)
        ax.text(.06, .38, "AI Challenge 2026 · основной этап", color=MUTED, size=16); pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Данные и метрика", 2)
        bullets(ax, ["8 964 обучающих и 669 тестовых объектов; каждый объект содержит NPZ-меш и сетку 3×2 из шести рендеров.",
                     "Итог: 10 × F1(quality) + 10 × weighted-F1(artefacts).",
                     "quality строго равен отсутствию всех дефектов во всех 8 964 строках; это используется при OOF-калибровке."])
        ax.text(.08, .34, "good: 1 372 (15.3%)", color=MINT, size=22, weight="bold"); pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Дисбаланс классов", 3)
        plot = fig.add_axes((.14, .12, .76, .68)); names = [x.removeprefix("OUTPUT:") for x in counts.index]
        bars = plot.barh(names[::-1], counts.values[::-1], color=ACCENT, alpha=.9)
        plot.set_facecolor(BG); plot.tick_params(colors=FG, labelsize=12)
        for spine in plot.spines.values(): spine.set_visible(False)
        for bar, value in zip(bars, counts.values[::-1]): plot.text(value + 25, bar.get_y()+bar.get_height()/2, str(int(value)), color=FG, va="center")
        pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Архитектура", 4)
        boxes = [("6 views\n512×512", .08, .62), ("shared\nConvNeXt", .30, .62), ("mean/max/std\n+ attention", .52, .62), ("11 sigmoid\nheads", .78, .62),
                 ("NPZ topology +\nrender occupancy", .20, .30), ("MLP + CatBoost", .52, .30), ("OOF blend +\nF1 thresholds", .78, .30)]
        for text, x, y in boxes:
            ax.text(x, y, text, color=FG, size=16, ha="center", va="center", bbox=dict(boxstyle="round,pad=.7", fc="#18213a", ec=ACCENT, lw=1.5))
        for a,b in [((.16,.62),(.23,.62)),((.38,.62),(.45,.62)),((.61,.62),(.70,.62)),((.34,.30),(.43,.30)),((.63,.30),(.70,.30)),((.58,.53),(.58,.39))]:
            ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=MINT, lw=2))
        pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Интерпретируемые признаки", 5)
        bullets(ax, ["Топология: компоненты связности, boundary/non-manifold edges, Euler characteristic, дубликаты и неиспользуемые вершины.",
                     "Форма: PCA, bbox, robust occupancy, площадь, объём, длины рёбер и согласованность нормалей.",
                     "Рендер: заполненность, пустые виды, bbox объекта, детализация и межвидовой разброс.",
                     "Эти признаки особенно полезны для open, set, simple, lowpoly, scale и partial."], gap=.12)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Валидация", 6)
        bullets(ax, ["3-fold iterative multilabel stratification, random seed 42.", "Все нормализации оцениваются только на train-части fold.",
                     "Веса ансамбля и пороги подбираются только на OOF; test не участвует.", "Финальный inference усредняет fold-модели и horizontal-flip TTA."])
        pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Результаты экспериментов", 7)
        rows = [("Geometry CatBoost", load_metric(models / "catboost.json")), ("Base ConvNeXt", load_metric(models / "calibration.json")),
                ("runB ConvNeXt-base", load_metric(ROOT / model_default("models_runB/calibration.json"))),
                ("4-source per-class blend", load_metric(models / "ensemble_runB_per_class.json"))]
        table = [[name, *(f"{metric[k]:.4f}" if metric else "pending" for k in ("quality_f1","artefacts_f1","score"))] for name, metric in rows]
        artist = ax.table(cellText=table, colLabels=["Model", "F1 quality", "F1 artefacts", "Final"], cellLoc="center", bbox=(.08,.37,.84,.34))
        artist.auto_set_font_size(False); artist.set_fontsize(14)
        for (r,c), cell in artist.get_celld().items(): cell.set_edgecolor(BG); cell.set_facecolor(ACCENT if r == 0 else "#18213a"); cell.get_text().set_color(FG)
        ax.text(.08, .23, f"Leaderboard: {args.leaderboard}", color=MINT, size=20, weight="bold")
        ax.text(.08, .15, "OOF: выбор checkpoint, весов и порогов создаёт оптимизм оценки.", color=MUTED, size=14)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Интерпретируемость и fail cases", 8)
        bullets(ax, ["Grad-CAM объясняет логит одного базового ConvNeXt без TTA; это не сегментация и не объяснение всего ансамбля.",
                     "Local SHAP объясняет одну модель CatBoost; raw/z-score дают геометрический контекст.",
                     "Тест: good, defect и borderline — без утверждений о скрытой истине. Валидация: четыре подтверждённые ошибки относительно train.csv, с шестью ракурсами и порогами."], gap=.15)
        pdf.savefig(fig); plt.close(fig)

        fig, ax = canvas("Воспроизводимость", 9)
        bullets(ax, ["Скачивание официального архива, установка зависимостей, feature extraction, обучение и inference запускаются командами из README.",
                     "Сохраняются fold assignment, checkpoints, feature normalization, OOF probabilities, blend weights и thresholds.",
                     "Валидатор проверяет 669 test ID, plain-поля abstract ... quality, отсутствие пропусков и бинарность.",
                     "Полный Colab-ноутбук выполнен на T4: установка, данные, inference и визуализации. CSV совпадает с FP32-эталоном побайтово: 7 359 меток без расхождений."], gap=.13)
        pdf.savefig(fig); plt.close(fig)

        audit_path = ROOT / "reports/runB_calibration_audit.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())["pooled"]
            fig, ax = canvas("Проверка калибровки и неудачные подходы", 10)
            bullets(ax, [f"Пороги на двух folds, оценка на третьем: прежний ансамбль {audit['previous']['score']:.4f}; runB 50% {audit['fixed_half']['score']:.4f}; веса по классам {audit['per_class']['score']:.4f}.",
                         "Это не полностью nested CV: старые веса ансамбля подбирались на всех OOF-строках.",
                         "Logistic stacking: same-label 14.2524, cross-label 14.0549 на отложенной калибровке. Оба отклонены.",
                         "Слабые классы: intersection, open, artifacts. Подробные метрики и логи сохранены в reports/."], gap=.145, size=16)
            pdf.savefig(fig); plt.close(fig)
        notebook_path = ROOT / "notebooks/visualization_colab_executed.ipynb"
        if notebook_path.exists():
            notebook = json.loads(notebook_path.read_text())
            for cell_index, title, page in [(8, "Grad-CAM: компонент ConvNeXt, noisy", 11),
                                            (10, "Локальные вклады CatBoost: noisy", 12),
                                            (12, "Тест: уверенные и пограничные примеры", 13)]:
                for output in notebook["cells"][cell_index].get("outputs", []):
                    png = output.get("data", {}).get("image/png")
                    if png:
                        fig, ax = canvas(title, page)
                        plot = fig.add_axes((.08, .07, .84, .75))
                        plot.imshow(plt.imread(io.BytesIO(base64.b64decode(png)), format="png"))
                        plot.axis("off"); pdf.savefig(fig); plt.close(fig)
                        break
        gallery_path = ROOT / "reports/validation_failures.png"
        if gallery_path.exists():
            gallery = plt.imread(gallery_path)
            half = gallery.shape[0] // 2
            for page, title, pixels, notes in [
                (14, "Валидация: ошибки quality", gallery[:half],
                 "Разметка: лодкоподобный объект — simple; трубчатый — good. Гладкость не заменяет семантику критерия."),
                (15, "Валидация: ошибки scale и partial", gallery[half:],
                 "Разметка: мелкие элементы — set, не scale; винтообразный объект — partial. Метки не изменялись.")]:
                fig, ax = canvas(title, page)
                plot = fig.add_axes((.08, .18, .84, .64))
                plot.imshow(pixels); plot.axis('off')
                ax.text(.08, .12, '\n'.join(textwrap.wrap(notes, 105)), color=FG, size=12, va='top')
                ax.text(.08, .045, 'Выбраны крайние ошибки OOF; не репрезентативная выборка и не скрытые test labels.', color=MUTED, size=11)
                pdf.savefig(fig); plt.close(fig)
        replay_path = ROOT / "reports/fp32_colab_comparison.json"
        if replay_path.exists():
            replay = json.loads(replay_path.read_text())
            fig, ax = canvas("Colab: проверенный результат и ограничения", 16)
            bullets(ax, [
                "Google Colab CLI: T4, загрузка checkpoint-архива с проверкой SHA-256, 669 PNG + 669 NPZ, полный inference всех трёх семейств ConvNeXt.",
                f"FP32 WSL против T4: {replay['changed_labels']} изменённых меток на {replay['rows']} объектах. Максимальный сдвиг вероятности {replay['probabilities']['max_absolute_difference']:.2e}. CSV побайтово идентичен.",
                "Причина прежнего расхождения intersection — TF32 в cuDNN. Отключение TF32 устранило расхождение без изменения весов и порогов. Исторический CSV сохранён отдельно.",
                "Полный bootstrap и визуализации прошли в чистом Colab: 5 + 9 кодовых ячеек без ошибок. Сессия остановлена после скачивания. Полное обучение и leaderboard ещё не подтверждены."], gap=.155, size=15)
            pdf.savefig(fig); plt.close(fig)
        stability_path = ROOT / "reports/threshold_stability.json"
        if stability_path.exists():
            stability = json.loads(stability_path.read_text())['results']
            fig, ax = canvas("Регуляризация порогов: отрицательный результат", 17)
            text = '; '.join(f"{r['method']}: {r['heldout_threshold_metrics']['score']:.4f}" for r in stability)
            bullets(ax, [text,
                         "Веса и quality rule фиксированы; пороги настраиваются на двух исходных folds, оценка — на третьем. Test не используется.",
                         "Все пять альтернатив хуже точных порогов. Финальный CSV не изменён; сглаживание не решило вопрос воспроизводимости.",
                         "EfficientNetV2: полная OOF-проверка отклонила модель. При доле 25%: 14.3722 против 14.4637; ухудшение на всех трёх folds. Предварительный выигрыш не подтвердился."], gap=.15, size=15)
            pdf.savefig(fig); plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__": main()
