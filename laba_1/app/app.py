import argparse
import os
import onnxruntime as ort
import numpy as np
from PIL import Image
import gradio as gr

import torch
from torchvision import transforms


def load_classes(classes_path: str):
	idx_to_class = {}
	with open(classes_path, 'r', encoding='utf-8') as f:
		for line in f:
			idx, name = line.strip().split('\t')
			idx_to_class[int(idx)] = name
	return idx_to_class


def build_preprocess(image_size: int):
	mean = [0.485, 0.456, 0.406]
	std = [0.229, 0.224, 0.225]
	return transforms.Compose([
		transforms.Resize((image_size, image_size)),
		transforms.ToTensor(),
		transforms.Normalize(mean=mean, std=std),
	])


def predict(image: Image.Image, sess: ort.InferenceSession, preprocess, idx_to_class):
	img = image.convert('RGB')
	tensor = preprocess(img).unsqueeze(0).numpy()
	logits = sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: tensor})[0]
	probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()[0]
	pred_idx = int(np.argmax(probs))
	pred_class = idx_to_class[pred_idx]
	return {idx_to_class[i]: float(probs[i]) for i in range(len(idx_to_class))}, pred_class


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--model_path', type=str, required=True)
	parser.add_argument('--image_size', type=int, default=224)
	parser.add_argument('--class_names', type=str, default="")
	args = parser.parse_args()

	sess = ort.InferenceSession(args.model_path, providers=['CPUExecutionProvider'])
	preprocess = build_preprocess(args.image_size)

	# классы: либо из аргумента, либо из соседнего classes.txt
	if args.class_names:
		idx_to_class = {i: name for i, name in enumerate([c.strip() for c in args.class_names.split(',')])}
	else:
		classes_path = os.path.join(os.path.dirname(args.model_path), 'classes.txt')
		idx_to_class = {}
		with open(classes_path, 'r', encoding='utf-8') as f:
			for line in f:
				idx, name = line.strip().split('\t')
				idx_to_class[int(idx)] = name

	def _infer(img: Image.Image):
		probs_map, pred = predict(img, sess, preprocess, idx_to_class)
		return pred, probs_map

	demo = gr.Interface(
		fn=_infer,
		inputs=gr.Image(type='pil'),
		outputs=[gr.Label(num_top_classes=1), gr.Label()],
		title="Классификация инструментов (ONNX)",
		description="Загрузите изображение музыкального инструмента",
	)
	demo.launch()


if __name__ == '__main__':
	main()
