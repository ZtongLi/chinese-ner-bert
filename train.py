import argparse
import json
from pathlib import Path

import swanlab
from seqeval.metrics import precision_score, recall_score
from swanlab.integration.transformers import SwanLabCallback
from transformers import BertTokenizer, DataCollatorForTokenClassification, Trainer, TrainingArguments

from data import IGNORE_INDEX, prepare_data
from model import load_model


def run(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    tokenizer = BertTokenizer.from_pretrained(config["model_path"])
    data, labels = prepare_data(config, tokenizer)
    model = load_model(config["model_path"], len(labels))
    eps = 1e-8

    def compute_metrics(result):
        predictions = result.predictions.argmax(axis=-1)
        true_predictions = []
        true_labels = []
        for prediction, target in zip(predictions, result.label_ids):
            true_predictions.append([labels[prediction[i]] for i, tag in enumerate(target) if tag != IGNORE_INDEX])
            true_labels.append([labels[tag] for tag in target if tag != IGNORE_INDEX])
        precision = precision_score(true_labels, true_predictions, zero_division=0)
        recall = recall_score(true_labels, true_predictions, zero_division=0)
        f1 = 2 * precision * recall / (precision + recall + eps)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    arguments = TrainingArguments(
        output_dir=config["output_dir"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        num_train_epochs=config["epochs"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        seed=config["seed"],
        report_to=[],
        save_safetensors=False,
    )

    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=data["train"],
        eval_dataset=data["dev"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[SwanLabCallback(project="ner_project", experiment_name=config["experiment_name"])],
    )
    trainer.train()

    best_model = Path(config["output_dir"]) / "best_model"
    trainer.save_model(best_model)
    tokenizer.save_pretrained(best_model)
    metrics = trainer.evaluate(data["test"], metric_key_prefix="test")
    (Path(config["output_dir"]) / "test_results.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    swanlab.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    run(parser.parse_args().config)
