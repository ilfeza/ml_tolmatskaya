# Проект: Классификация изображений (музыкальные инструменты)

## Обзор
Проект демонстрирует дообучение предобученных моделей (`timm`) на собственном датасете (минимум 3 класса), логирование метрик по эпохам, построение кривых обучения и матрицы ошибок, экспорт лучшей модели в ONNX (для CPU) и локальное приложение на Gradio.

## Структура
```
./
  data_combined/       # ваш датасет со сплитами train/val/test
    train/
    val/
    test/
  experiments/
    train.py           # обучение и оценка
    config.py          # дата-классы конфигураций
    data.py            # датасеты и трансформации
    utils.py           # утилиты: сиды, логирование, графики, onnx-экспорт
    runs/              # логи/графики/чекпойнты по экспериментам
  app/
    app.py             # Gradio-приложение, инференс ONNX
  notebooks/
    experiments.ipynb  # эксперименты с подбором гиперпараметров
  requirements.txt
  README.md
```

## Установка окружения
```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Данные
- Датасет уже подготовлен в `data_combined/{train,val,test}/<class_name>/*`.
- Краткое описание набора — в `data/README.md`.

## Обучение
Пример запуска (значения по умолчанию заданы в `experiments/config.py`):
```bash
python experiments/train.py \
  --data_dir data_combined \
  --output_dir experiments/runs \
  --model_families resnetv2 tf_efficientnetv2 \
  --epochs 10 \
  --batch_size 32 \
  --lr 3e-4
```
Что делает скрипт:
- фиксирует генераторы случайных чисел;
- создает `runs/<timestamp>` с CSV-логом по эпохам, графиками кривых обучения и матрицей ошибок;
- обучает модели из двух семейств `timm` с заменой головы, стратегией (un)freeze и аугментациями;
- сохраняет лучший чекпойнт и экспортирует ONNX `model.onnx`.

## Оценка
- Точность (accuracy) и матрица ошибок сохраняются в `runs/<timestamp>/`.
- Кривые обучения обновляются после каждой эпохи.

## Экспорт ONNX
Экспорт выполняется автоматически в конце обучения в `runs/<timestamp>/model.onnx`.

## Gradio приложение
Запуск локально:
```bash
python app/app.py --model_path experiments/runs/<timestamp>/model.onnx --class_names "drum,guitar,piano"
```
Откроется интерфейс для загрузки изображения и получения предсказания.

## Репродуктивность
- Сиды фиксируются для `python`, `numpy`, `torch`, `torch.backends.cudnn`.
- Конфигурация параметров в дата-классах `experiments/config.py`.

## Примечания
- Если нет GPU, используйте более легкие модели и меньше эпох.
- Убедитесь, что препроцессинг в приложении соответствует обучению (нормализация и размер).
