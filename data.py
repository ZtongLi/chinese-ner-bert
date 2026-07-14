# `pathlib` 是 Python 标准库，提供面向对象的文件路径操作；
# `Path` 类可以方便地读取文件、拼接路径等。
from pathlib import Path


# IGNORE_INDEX 用于标记需要被损失函数忽略的位置（如 [CLS]、[SEP] 和填充位置）。
# 在 PyTorch 的 CrossEntropyLoss 中，传入 -100 的目标值会自动被忽略。
IGNORE_INDEX = -100


def read_bio(path):
    """读取 BIO 格式的 NER 数据文件。

    文件格式要求：
      - 每行包含一个 token 及其对应的标签，用空白字符分隔，例如：
        北 B-LOC
        京 I-LOC
      - 句子之间用空行分隔。

    返回一个列表，其中每个元素是一个二元组 (tokens, labels)，
    分别表示一个句子的 token 列表和标签列表。
    """
    # data: 存储所有句子的 (tokens, labels) 对
    # tokens / labels: 临时存储当前正在读取的句子的 token 和标签
    data, tokens, labels = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        # 如果当前行不为空，说明是一个 token-label 对
        if line:
            # 按空白切分，得到 token 和 label
            token, label = line.split()
            tokens.append(token)
            labels.append(label)
        # 如果当前行为空且 tokens 不为空，说明一个句子读取完毕
        elif tokens:
            data.append((tokens, labels))
            # 重置临时变量，准备读取下一个句子
            tokens, labels = [], []
    # 处理文件末尾没有空行的情况：如果还有未保存的 tokens，也加入 data
    if tokens:
        data.append((tokens, labels))
    return data


def prepare_data(config, tokenizer):
    """根据配置读取数据、构建标签表，并生成模型输入。

    参数:
        config (dict): 实验配置字典，包含训练/验证/测试文件路径、
                       模型路径、最大序列长度等信息。

    返回:
        datasets (dict): 包含 "train"/"dev"/"test" 三个键的字典，
                         每个键对应一个样本列表，样本为包含 input_ids、
                         attention_mask、token_type_ids、labels 的字典。
        labels (list): 标签列表，按 ["O", 其他标签...] 的顺序排列。
    """
    # 读取训练、验证、测试数据
    train = read_bio(config["train_file"])
    dev = read_bio(config["dev_file"])
    test = read_bio(config["test_file"])

    # 从训练集标签中收集所有唯一标签，并排序
    labels = sorted({label for _, tags in train for label in tags})
    # 将 "O"（非实体标签）放到最前面，其余标签保持字母顺序。
    # 这是 NER 任务中常见的约定，"O" 通常对应标签 ID 0。
    labels = ["O"] + [label for label in labels if label != "O"]
    # 构建标签到整数的映射字典
    label2id = {label: index for index, label in enumerate(labels)}
    vocab = tokenizer.get_vocab()

    # 准备最终的数据集字典
    datasets = {}
    for name, data in (("train", train), ("dev", dev), ("test", test)):
        datasets[name] = []
        for tokens, tags in data:
            # 截断 token 序列，留出 [CLS] 和 [SEP] 两个特殊 token 的位置
            tokens = tokens[: config["max_length"] - 2]
            # input_ids: [CLS] + 每个 token 对应的 ID + [SEP]
            input_ids = [tokenizer.cls_token_id]
            # 对于每个 token，先转小写再在词表中查找；如果找不到则使用 [UNK]（未知词）
            input_ids += [
                tokenizer.convert_tokens_to_ids(token.lower()) if token.lower() in vocab else tokenizer.unk_token_id
                for token in tokens
            ]
            input_ids += [tokenizer.sep_token_id]
            datasets[name].append(
                {
                    # token 对应的 ID 序列
                    "input_ids": input_ids,
                    # attention_mask: 1 表示真实 token，0 表示填充位置
                    "attention_mask": [1] * len(input_ids),
                    # token_type_ids: BERT 用于区分句子 A/B，这里单句全部为 0
                    "token_type_ids": [0] * len(input_ids),
                    # labels: [CLS] 和 [SEP] 位置设为 IGNORE_INDEX(-100)，
                    # 真实 token 位置设为对应标签 ID
                    "labels": [IGNORE_INDEX] + [label2id[tag] for tag in tags[: len(tokens)]] + [IGNORE_INDEX],
                }
            )
    return datasets, labels
