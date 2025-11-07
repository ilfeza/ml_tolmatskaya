from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
	data_dir: str = "data_combined"
	image_size: int = 224
	num_workers: int = 4
	normalize_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
	normalize_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
	augment: bool = True
	val_split: float = 0.2
	random_seed: int = 42


@dataclass
class TrainConfig:
	model_families: List[str] = field(default_factory=lambda: ["resnetv2", "tf_efficientnetv2"])  # два семейства
	epochs: int = 10
	batch_size: int = 32
	learning_rate: float = 3e-4
	optimizer: str = "adamw"  # adam, sgd, adamw
	scheduler: Optional[str] = "cosine"  # None, step, cosine
	weight_decay: float = 1e-4
	freeze_backbone_epochs: int = 2  # стратегия фриза
	mixed_precision: bool = True
	device: str = "cuda"


@dataclass
class ProjectConfig:
	output_dir: str = "experiments/runs"
	save_every_epoch: bool = True
	best_metric: str = "val_accuracy"


@dataclass
class Config:
	data: DataConfig = field(default_factory=DataConfig)
	train: TrainConfig = field(default_factory=TrainConfig)
	project: ProjectConfig = field(default_factory=ProjectConfig)


def add_argparse_arguments(parser):
    # Instantiate configs to access default values instead of referencing dataclass fields on the class
    data_defaults = DataConfig()
    train_defaults = TrainConfig()
    project_defaults = ProjectConfig()

    parser.add_argument("--data_dir", type=str, default=data_defaults.data_dir)
    parser.add_argument("--output_dir", type=str, default=project_defaults.output_dir)
    parser.add_argument("--image_size", type=int, default=data_defaults.image_size)
    parser.add_argument("--epochs", type=int, default=train_defaults.epochs)
    parser.add_argument("--batch_size", type=int, default=train_defaults.batch_size)
    parser.add_argument("--lr", type=float, default=train_defaults.learning_rate)
    parser.add_argument("--optimizer", type=str, default=train_defaults.optimizer)
    parser.add_argument("--scheduler", type=str, default=train_defaults.scheduler)
    parser.add_argument("--weight_decay", type=float, default=train_defaults.weight_decay)
    parser.add_argument("--freeze_backbone_epochs", type=int, default=train_defaults.freeze_backbone_epochs)
    parser.add_argument("--model_families", type=str, nargs="+", default=train_defaults.model_families)
    parser.add_argument("--device", type=str, default=train_defaults.device)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--val_split", type=float, default=data_defaults.val_split)
    parser.add_argument("--seed", type=int, default=data_defaults.random_seed)
    return parser


def build_config_from_args(args) -> Config:
	cfg = Config()
	cfg.data.data_dir = args.data_dir
	cfg.data.image_size = args.image_size
	cfg.data.val_split = args.val_split
	cfg.data.random_seed = args.seed
	cfg.train.epochs = args.epochs
	cfg.train.batch_size = args.batch_size
	cfg.train.learning_rate = args.lr
	cfg.train.optimizer = args.optimizer
	cfg.train.scheduler = args.scheduler
	cfg.train.weight_decay = args.weight_decay
	cfg.train.freeze_backbone_epochs = args.freeze_backbone_epochs
	cfg.train.model_families = args.model_families
	cfg.train.device = args.device
	cfg.train.mixed_precision = not args.no_amp
	cfg.project.output_dir = args.output_dir
	return cfg
