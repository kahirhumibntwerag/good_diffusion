import os
from good_diffusion.logging import MetricLogger
import wandb
import good_diffusion.distributed as distributed
import logging
from omegaconf import OmegaConf, ListConfig
from good_diffusion.utils.utils import covert_log_tensor_dict_to_np
import torch
from collections.abc import Iterable
logger = logging.getLogger("good_diffusion")


class Logger:
    metric_logger = None
    logger_colorizer = dict()

    def __init__(self, output_dir, logger_config=None):
        self.output_dir = output_dir
        self.logger_config = logger_config
        self.image_logger_config = OmegaConf.create({
            'img_log_iter_frequency': logger_config.image_logger.get('img_log_iter_frequency', 100),
            'max_images_to_log': logger_config.image_logger.get('max_images_to_log', 1),
            'clamp_log_images': logger_config.image_logger.get('clamp_log_images', True),
            'rescale_log_images': logger_config.image_logger.get('rescale_log_images', False),
            'save_on_local': logger_config.image_logger.get('save_on_local', False),
        })
        self.images_save_dir = os.path.join(self.output_dir, "images")
        os.makedirs(self.images_save_dir, exist_ok=True)

        self.input_keys = ['image']
        self.cond_key = []

    def set_metric_logger(self):
        metrics_file = os.path.join(
            self.output_dir, "training_metrics.json")
        self.metric_logger = MetricLogger(
            delimiter="  ", output_file=metrics_file)

    def set_colorizer(self, input_keys=None, cond_key=None):
        self.input_keys = input_keys
        self.cond_key = cond_key or []
        from good_diffusion.logger.baseColorize import AutoColorizer
        from good_diffusion.utils.utils import get_obj_from_str
        self.logger_colorizer.update({
            'auto': AutoColorizer(),
        })

        colorizer_config = self.logger_config.get('colorizer', None)
        if None:
            return 0

        def _process_splits(splits_list):
            # print('splits_list', splits_list, type(splits_list))
            if isinstance(splits_list, str):
                splits_list = splits_list.split(',')
                splits_list = [int(_) for _ in splits_list]
            # see if splits_list is a iterable
            elif isinstance(splits_list, ListConfig):
                splits_list = list(splits_list)
            elif isinstance(splits_list, Iterable):
                pass
            else:
                splits_list = [splits_list]
            return splits_list

        self.input_colorizer = colorizer_config.params.get(
            'input_colorizer', None) or []
        self.conditional_colorizer = colorizer_config.params.get(
            'conditional_colorizer', None) or []
        self.prediction_colorizer = colorizer_config.params.get(
            'prediction_colorizer', None) or []

        extra_colorizers = []
        extra_colorizers += self.input_colorizer
        extra_colorizers += self.conditional_colorizer
        extra_colorizers += self.prediction_colorizer

        extra_colorizers = set(extra_colorizers)
        if 'auto' in extra_colorizers:
            extra_colorizers.remove('auto')

        colorizer_cls = get_obj_from_str(colorizer_config.target)
        self.logger_colorizer.update({
            k: colorizer_cls(k)
            for k in extra_colorizers
        })

        self.input_splits = _process_splits(
            colorizer_config.params.get('input_splits', None))
        self.conditional_splits = _process_splits(
            colorizer_config.params.get('conditional_splits', None))
        self.prediction_splits = _process_splits(
            colorizer_config.params.get('prediction_splits', None))

        # assert len(self.input_splits) == len(
        #     self.input_colorizer), f"input_keys: {self.input_splits}, input_colorizer: {self.input_colorizer}"
        # assert len(self.conditional_splits) == len(
        #     self.conditional_colorizer), f"cond_key: {self.conditional_splits}, conditional_colorizer: {self.conditional_colorizer}"
        # assert len(self.prediction_splits) == 0 or len(
        #     self.prediction_colorizer) == 1, f"prediction_keys: {self.prediction_splits}, prediction_colorizer: {self.prediction_colorizer}"

    def set_wandb_logger(self, cfg):
        if distributed.is_main_process() and distributed.get_local_rank() == 0:
            wandb_cache_dir = os.path.join(self.output_dir, "wandb")
            os.makedirs(wandb_cache_dir, exist_ok=True)
            logging.info(f"wandb will be saved at {wandb_cache_dir}")
            run = wandb.init(
                # Set the project where this run will be logged
                project="good_diffusion",
                name=os.path.basename(self.output_dir),
                # Track hyperparameters and run metadata
                config=OmegaConf.to_container(
                    cfg, resolve=True, throw_on_missing=True),
                dir=wandb_cache_dir,
                mode="online" if "WANDB_API_KEY" in os.environ else "offline",
            )

    def info(self, msg):
        logging.info(msg)

    def update_metric_logger(self, logger_dict):
        if self.metric_logger is not None:
            self.metric_logger.update(**logger_dict)

    def wandb_log(self, data, step):
        wandb.log(data, step=step)

    def convert_log_images_to_np(
            self,
            imgs_to_log,
            suffix='',
            colorizes=None,):
        # REMEMBER CONVERT IMAGE TO RGBA!
        colorizes = {}

        # _imgs_to_plot = {}

        if not isinstance(imgs_to_log, dict):
            imgs_to_log = {"imgs_to_log": imgs_to_log}

        for img_key in imgs_to_log.keys():
            N = min(imgs_to_log[img_key].shape[0],
                    self.image_logger_config.max_images_to_log)
            img = imgs_to_log[img_key][:N]
            # print('img', img.shape, img_key, img.max(), img.min())
            if isinstance(img, torch.Tensor):
                img = img.detach().cpu()
                if self.image_logger_config.clamp_log_images and "heatmap" not in img_key:
                    img = torch.clamp(imgs_to_log[img_key], -1.0, 1.0)
            imgs_to_log[img_key] = img

        # print('---- imgs_to_log', imgs_to_log.keys())

        for img_key in imgs_to_log:
            if 'heatmap' in img_key:
                colorizes[img_key] = (None, None)
            elif img_key in self.input_keys:
                # if len(self.input_colorizer) == 0:
                #     colorizes[img_key] = (None, None)
                # else:
                colorizes[img_key] = ([self.logger_colorizer[_]
                                      for _ in self.input_colorizer], self.input_splits)

            elif img_key in self.cond_key:
                # if len(self.conditional_colorizer) == 0:
                #     colorizes[img_key] = (None, None)
                # else:
                colorizes[img_key] = ([self.logger_colorizer[_]
                                      for _ in self.conditional_colorizer], self.conditional_splits)
            else:
                # if len(self.prediction_colorizer) == 0:
                #     colorizes[img_key] = (None, None)
                # else:
                colorizes[img_key] = ([self.logger_colorizer[_]
                                      for _ in self.prediction_colorizer], self.prediction_splits)
        '''
            colorizes = {
                'image' : ([colorizer_a, colorizer_b, colorizer_c], [1,2,3]),
            }
        '''

        # for k, v in colorizes.items():
        #     print(f"colorizes: {k} -> {v}")

        imgs_to_log = covert_log_tensor_dict_to_np(
            imgs_to_log,
            num_of_samples=N,
            save_dir=self.images_save_dir,
            suffix=suffix,
            rescale=self.image_logger_config.rescale_log_images,
            colorizes=colorizes,
            save_on_local=self.image_logger_config.save_on_local,
        )

        return imgs_to_log
