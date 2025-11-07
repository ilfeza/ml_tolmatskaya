import os
import argparse
from typing import Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import timm

from config import add_argparse_arguments, build_config_from_args
from data import make_dataloaders
from utils import (
	fix_seeds,
	ensure_dir,
	now_run_dir,
	accuracy_from_logits,
	save_checkpoint,
	update_csv_log,
	plot_curves,
	save_confusion,
	export_onnx,
)


def build_model(model_name: str, num_classes: int) -> nn.Module:
	"""
	Создает предобученную модель из библиотеки timm и меняет последний слой под наши классы.
	
	Args:
		model_name: название модели (например, "resnetv2_50")
		num_classes: количество классов для классификации (у нас 3: drum, guitar, piano)
	
	Returns:
		Модель PyTorch готовая к обучению
	"""
	model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
	return model


def get_optimizer(params, name: str, lr: float, weight_decay: float):
	"""
	Создает оптимизатор для обновления весов модели в процессе обучения.
	
	Args:
		params: параметры модели для оптимизации
		name: название оптимизатора ('adam', 'sgd', 'adamw')
		lr: скорость обучения (learning rate) - насколько сильно меняем веса за шаг
		weight_decay: регуляризация для предотвращения переобучения
	
	Returns:
		Оптимизатор PyTorch
	"""
	name = name.lower()
	if name == 'adam':
		return optim.Adam(params, lr=lr, weight_decay=weight_decay)
	elif name == 'sgd':
		return optim.SGD(params, lr=lr, weight_decay=weight_decay, momentum=0.9, nesterov=True)
	elif name == 'adamw':
		return optim.AdamW(params, lr=lr, weight_decay=weight_decay)
	else:
		raise ValueError(f"Unknown optimizer: {name}")


def get_scheduler(optimizer, name: str, epochs: int):
	"""
	Создает планировщик для изменения скорости обучения во время тренировки.
	Это помогает модели лучше сходиться.
	
	Args:
		optimizer: оптимизатор, для которого создается планировщик
		name: тип планировщика ('step', 'cosine' или None)
		epochs: общее количество эпох обучения
	
	Returns:
		Планировщик обучения PyTorch или None
	"""
	if name is None or name.lower() == 'none':
		return None
	name = name.lower()
	if name == 'step':
		# Уменьшает LR в 10 раз через каждую треть эпох
		return optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 3, 1), gamma=0.1)
	elif name == 'cosine':
		# Плавно уменьшает LR по косинусоиде от начального до нуля
		return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
	else:
		raise ValueError(f"Unknown scheduler: {name}")


def train_one_epoch(model, loader, criterion, optimizer, device, use_amp=False):
	"""
	Обучает модель на одной эпохе (проход по всем данным).
	
	Процесс:
	1. Берёт пакет изображений из DataLoader
	2. Получает предсказания модели
	3. Считает ошибку (loss)
	4. Обновляет веса модели через обратное распространение
	5. Повторяет для всех пакетов
	
	Args:
		model: модель для обучения
		loader: DataLoader с обучающими данными
		criterion: функция потерь (CrossEntropyLoss)
		optimizer: оптимизатор для обновления весов
		device: 'cuda' или 'cpu'
		use_amp: использовать ли автоматическое смешанное обучение (ускоряет на GPU)
	
	Returns:
		(средняя_ошибка, точность_в_процентах)
	"""
	# Устанавливаем режим обучения (включает dropout, batchnorm и т.д.)
	model.train()
	running_loss, running_correct, total = 0.0, 0, 0
	
	# AMP (Automatic Mixed Precision) - ускорение на GPU через half precision
	amp_enabled = use_amp and str(device).startswith('cuda')
	scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
	
	# Проходим по всем пакетам данных
	for images, targets in tqdm(loader, desc='train', leave=False):
		# Переносим данные на GPU если доступно
		images = images.to(device)
		targets = targets.to(device)
		
		# Обнуляем градиенты от предыдущего шага
		optimizer.zero_grad(set_to_none=True)
		
		# Включаем AMP для ускорения вычислений на GPU
		with torch.amp.autocast('cuda', enabled=amp_enabled):
			logits = model(images)  # Получаем предсказания модели
			loss = criterion(logits, targets)  # Считаем ошибку
		
		# Обратное распространение + обновление весов
		if amp_enabled:
			scaler.scale(loss).backward()  # Получаем градиенты
			scaler.step(optimizer)  # Обновляем веса
			scaler.update()
		else:
			loss.backward()  # Получаем градиенты
			optimizer.step()  # Обновляем веса
		
		# Считаем метрики
		pred = logits.argmax(dim=1)  # Берем класс с максимальной вероятностью
		running_loss += loss.item() * images.size(0)
		running_correct += (pred == targets).sum().item()
		total += images.size(0)
	
	# Возвращаем средние значения
	return running_loss / total, running_correct / total


def evaluate(model, loader, criterion, device):
	"""
	Оценивает качество модели на валидационных данных БЕЗ обучения.
	
	Отличия от train_one_epoch:
	- НЕ обновляет веса (torch.no_grad)
	- Собирает все предсказания для построения confusion matrix
	
	Args:
		model: модель для оценки
		loader: DataLoader с валидационными данными
		criterion: функция потерь
		device: 'cuda' или 'cpu'
	
	Returns:
		(средняя_ошибка, точность, y_true_список, y_pred_список)
	"""
	# Режим оценки (отключает dropout, batchnorm в inference mode)
	model.eval()
	running_loss, running_correct, total = 0.0, 0, 0
	y_true: List[int] = []  # Реальные метки
	y_pred: List[int] = []  # Предсказанные метки
	
	# Отключаем вычисление градиентов для экономии памяти
	with torch.no_grad():
		for images, targets in tqdm(loader, desc='val', leave=False):
			images = images.to(device)
			targets = targets.to(device)
			logits = model(images)  # Получаем предсказания
			loss = criterion(logits, targets)  # Считаем ошибку
			pred = logits.argmax(dim=1)  # Берем лучший класс
			
			# Считаем метрики
			running_loss += loss.item() * images.size(0)
			running_correct += (pred == targets).sum().item()
			total += images.size(0)
			
			# Сохраняем для confusion matrix
			y_true.extend(targets.detach().cpu().tolist())
			y_pred.extend(pred.detach().cpu().tolist())
	
	return running_loss / total, running_correct / total, y_true, y_pred


def main():
	"""
	Главная функция обучения.
	
	Процесс:
	1. Парсит аргументы командной строки
	2. Загружает и подготавливает данные
	3. Обучает несколько моделей из разных семейств
	4. Сохраняет результаты и экспортирует лучшую модель в ONNX
	"""
	# Парсинг аргументов командной строки
	parser = argparse.ArgumentParser()
	add_argparse_arguments(parser)
	args = parser.parse_args()
	cfg = build_config_from_args(args)

	# Фиксируем случайные числа для воспроизводимости результатов
	fix_seeds(cfg.data.random_seed)
	
	# Определяем устройство: GPU если доступно, иначе CPU
	device = cfg.train.device if torch.cuda.is_available() and cfg.train.device.startswith('cuda') else 'cpu'

	# Загружаем данные: создаем DataLoader'ы для обучения и валидации
	train_loader, val_loader, idx_to_class = make_dataloaders(
		data_dir=cfg.data.data_dir,
		image_size=cfg.data.image_size,
		mean=cfg.data.normalize_mean,
		std=cfg.data.normalize_std,
		augment=cfg.data.augment,
		batch_size=cfg.train.batch_size,
		num_workers=cfg.data.num_workers,
		val_split=cfg.data.val_split,
		random_seed=cfg.data.random_seed,
	)
	num_classes = len(idx_to_class)

	# Создаем папку для результатов (с timestamp'ом)
	run_dir = now_run_dir(cfg.project.output_dir)
	csv_log = os.path.join(run_dir, 'metrics.csv')
	
	# Сохраняем сопоставление индексов и названий классов
	with open(os.path.join(run_dir, 'classes.txt'), 'w', encoding='utf-8') as f:
		for i in range(num_classes):
			f.write(f"{i}\t{idx_to_class[i]}\n")

	# Функция потерь для классификации
	criterion = nn.CrossEntropyLoss()
	
	# Словари для хранения истории обучения и лучших моделей
	history_all_models: Dict[str, List[Dict]] = {}
	best_overall = {"model_name": None, "val_accuracy": -1.0, "state_path": None}

	# Сопоставление семейств моделей с конкретными названиями
	family_to_default = {
		"resnetv2": "resnetv2_50",
		"tf_efficientnetv2": "tf_efficientnetv2_b0",
		"vit": "vit_base_patch16_224",
	}

	# Обучаем каждую модель из списка семейств
	for family in cfg.train.model_families:
		# Получаем конкретное название модели из семейства
		model_name = family_to_default.get(family, family)
		model = build_model(model_name, num_classes).to(device)

		# СТРАТЕГИЯ FREEZE -> UNFREEZE:
		# Сначала обучаем только головку (последний слой), а весь backbone заморожен
		# Это помогает модели быстрее адаптироваться к новым данным
		if cfg.train.freeze_backbone_epochs > 0:
			for name, param in model.named_parameters():
				# Если это последний слой (fc/classifier/head) - разрешаем обучение
				if 'fc' in name or 'classifier' in name or 'head' in name:
					param.requires_grad = True
				# Все остальные слои замораживаем
				else:
					param.requires_grad = False
		else:
			# Если freeze_epochs=0, сразу учим всю модель
			for param in model.parameters():
				param.requires_grad = True

		# Создаем оптимизатор только для незамороженных параметров
		optimizer = get_optimizer(filter(lambda p: p.requires_grad, model.parameters()), cfg.train.optimizer, cfg.train.learning_rate, cfg.train.weight_decay)
		scheduler = get_scheduler(optimizer, cfg.train.scheduler, cfg.train.epochs)

		history: List[Dict] = []
		best_for_model = {"val_accuracy": -1.0, "state_path": None}

		# ЦИКЛ ОБУЧЕНИЯ ПО ЭПОХАМ
		for epoch in range(1, cfg.train.epochs + 1):
			# После N эпох с замороженным backbone - размораживаем всю модель
			if epoch == cfg.train.freeze_backbone_epochs + 1:
				for param in model.parameters():
					param.requires_grad = True
				# Пересоздаем оптимизатор уже для всех параметров
				optimizer = get_optimizer(model.parameters(), cfg.train.optimizer, cfg.train.learning_rate, cfg.train.weight_decay)
				if scheduler is not None:
					scheduler = get_scheduler(optimizer, cfg.train.scheduler, cfg.train.epochs - epoch + 1)

			# ОБУЧЕНИЕ модели на одной эпохе
			train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, use_amp=cfg.train.mixed_precision)
			
			# ОЦЕНКА качества на валидации
			val_loss, val_acc, y_true, y_pred = evaluate(model, val_loader, criterion, device)
			
			# Обновляем learning rate по расписанию
			if scheduler is not None:
				scheduler.step()

			# Сохраняем метрики в словарь
			row = {
				"family": family,
				"model": model_name,
				"epoch": epoch,
				"train_loss": train_loss,
				"train_accuracy": train_acc,
				"val_loss": val_loss,
				"val_accuracy": val_acc,
			}
			history.append(row)
			update_csv_log(csv_log, row)  # Записываем в CSV файл
			plot_curves(run_dir, history)  # Обновляем графики обучения

			# Если текущая модель лучше предыдущей лучшей - сохраняем её
			if val_acc > best_for_model["val_accuracy"]:
				best_for_model["val_accuracy"] = val_acc
				best_path = save_checkpoint(run_dir, model, f"best_{family}.pt")
				best_for_model["state_path"] = best_path
				save_confusion(run_dir, y_true, y_pred, idx_to_class)  # Строим confusion matrix

			# Опционально: сохраняем модель после каждой эпохи
			if cfg.project.save_every_epoch:
				save_checkpoint(run_dir, model, f"epoch_{epoch}_{family}.pt")

		# Сохраняем историю для этого семейства моделей
		history_all_models[family] = history

		# Проверяем, не стала ли эта модель лучшей среди всех
		if best_for_model["val_accuracy"] > best_overall["val_accuracy"]:
			best_overall = {
				"model_name": model_name,
				"val_accuracy": best_for_model["val_accuracy"],
				"state_path": best_for_model["state_path"],
			}

	# ЭКСПОРТ ЛУЧШЕЙ МОДЕЛИ В ONNX формат
	# Загружаем лучшую модель заново
	best_model = build_model(best_overall["model_name"], num_classes).to(device)
	best_model.load_state_dict(torch.load(best_overall["state_path"], map_location=device))
	export_onnx(run_dir, best_model, cfg.data.image_size, num_classes, device=device)

	# Выводим результаты
	print(f"Best model: {best_overall['model_name']} val_acc={best_overall['val_accuracy']:.4f}")
	print(f"Run artifacts saved to: {run_dir}")


if __name__ == "__main__":
	main()
