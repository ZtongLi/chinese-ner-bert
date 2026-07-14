from torch import nn
from transformers import BertModel

from data import IGNORE_INDEX


class BertForNer(nn.Module):
    def __init__(self, model_path, num_labels):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_path, add_pooling_layer=False)
        self.dropout = nn.Dropout(self.bert.config.hidden_dropout_prob)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        self.loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    def forward(self, input_ids, attention_mask, token_type_ids, labels):
        hidden_states = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state
        logits = self.classifier(self.dropout(hidden_states))
        loss = self.loss_function(logits.view(-1, logits.size(-1)), labels.view(-1))
        return loss, logits


def load_model(model_path, num_labels):
    return BertForNer(model_path, num_labels)
