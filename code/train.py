from args import get_args
from dataset import init_dataset
from model import init_model
from trainer import Trainer
import logging
from metrics import MetricsComputer


def init_logger():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def main():
    init_logger()
    logger = logging.getLogger(__name__)

    model_args, data_args, training_args = get_args()

    logger.info("Initializing model")
    model = init_model(model_args, device=training_args.device)

    logger.info("Initializing dataset")
    train_dataset, eval_dataset = init_dataset(data_args, seed=training_args.seed)

    # compute_metrics = MetricsComputer(
    #     lpips_model_path=data_args.lpips_model_path, 
    #     device=training_args.device
    # )

    logger.info("Starting training process")
    trainer = Trainer(
        diffusion=model,
        training_args=training_args,
        train_dataset=train_dataset,
        test_dataset=eval_dataset,
        # compute_metrics=compute_metrics
    )

    trainer.train()


if __name__ == '__main__':
    main()