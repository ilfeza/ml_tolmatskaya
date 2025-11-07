import os
import random
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def fix_seeds(seed: int = 42):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False


def ensure_dir(path: str):
	os.makedirs(path, exist_ok=True)


def now_run_dir(base_dir: str) -> str:
	stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	run_dir = os.path.join(base_dir, stamp)
	ensure_dir(run_dir)
	return run_dir


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
	pred = logits.argmax(dim=1)
	correct = (pred == targets).sum().item()
	return correct / targets.size(0)


def save_checkpoint(run_dir: str, model: nn.Module, name: str):
	ensure_dir(run_dir)
	path = os.path.join(run_dir, name)
	torch.save(model.state_dict(), path)
	return path


def update_csv_log(csv_path: str, row: Dict):
	df = pd.DataFrame([row])
	if not os.path.exists(csv_path):
		df.to_csv(csv_path, index=False)
	else:
		df.to_csv(csv_path, mode='a', header=False, index=False)


def plot_curves(run_dir: str, history: List[Dict]):
	# history: list of dicts per epoch
	epochs = [h['epoch'] for h in history]
	train_loss = [h['train_loss'] for h in history]
	val_loss = [h['val_loss'] for h in history]
	train_acc = [h['train_accuracy'] for h in history]
	val_acc = [h['val_accuracy'] for h in history]

	plt.figure(figsize=(8, 5))
	plt.plot(epochs, train_loss, label='train_loss')
	plt.plot(epochs, val_loss, label='val_loss')
	plt.xlabel('epoch')
	plt.ylabel('loss')
	plt.legend()
	plt.tight_layout()
	plt.savefig(os.path.join(run_dir, 'loss_curve.png'))
	plt.close()

	plt.figure(figsize=(8, 5))
	plt.plot(epochs, train_acc, label='train_acc')
	plt.plot(epochs, val_acc, label='val_acc')
	plt.xlabel('epoch')
	plt.ylabel('accuracy')
	plt.legend()
	plt.tight_layout()
	plt.savefig(os.path.join(run_dir, 'accuracy_curve.png'))
	plt.close()


def save_confusion(run_dir: str, y_true: List[int], y_pred: List[int], idx_to_class: Dict[int, str]):
	cm = confusion_matrix(y_true, y_pred)
	plt.figure(figsize=(6, 6))
	sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
		xticklabels=[idx_to_class[i] for i in range(len(idx_to_class))],
		yticklabels=[idx_to_class[i] for i in range(len(idx_to_class))])
	plt.ylabel('True')
	plt.xlabel('Predicted')
	plt.tight_layout()
	plt.savefig(os.path.join(run_dir, 'confusion_matrix.png'))
	plt.close()


def export_onnx(run_dir: str, model: nn.Module, image_size: int, num_classes: int, device: str = 'cpu') -> str:
	model = model.to(device)
	model.eval()
	dummy = torch.randn(1, 3, image_size, image_size, device=device)
	onnx_path = os.path.join(run_dir, 'model.onnx')
	torch.onnx.export(
		model, dummy, onnx_path,
		export_params=True,
		opset_version=17,
		do_constant_folding=True,
		input_names=['input'],
		output_names=['logits']
	)
	return onnx_path


