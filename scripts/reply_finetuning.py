"""
reply_finetuning.py — Qwen LoRA Fine-Tuning

Fine-tunes Qwen2.5-0.5B-Instruct with LoRA for customer reply generation.

Part D. You write `prepare_training_data` and `finetune_qwen`.
Given as is: the hyperparameters at the top of the file and `format_chat_prompt`,
which must stay word for word the same as the one in reply_base_model.py: the model
is generated with the prompt it was trained on.
"""

import time

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from utils import setup_logging

RANDOM_SEED = 42
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_R = 16
LORA_ALPHA = 32
NUM_EPOCHS = 3
BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 512

log = setup_logging("reply_ft")


def format_chat_prompt(intent: str, instruction: str) -> str:
    """Format input as a ChatML user message."""
    return (
        f"You are a helpful customer support agent for a fintech company.\n"
        f"The customer's intent is: {intent}\n\n"
        f"Customer message: {instruction}\n\n"
        f"Write a helpful, professional reply to the customer."
    )


# Training data preparation
def prepare_training_data(train_df):
    """
    Prepare chat-format training examples.

    Args:
    - train_df: the training split, with "intent", "instruction" and "response" columns.

    Returns:
    list[dict]: one {"messages": [user message, assistant message]} per usable row,
        where each message is {"role": ..., "content": ...}.

    Steps:
    1. First, skip the rows whose response is missing or shorter than 10 characters
       once stripped: there is nothing to learn from them.
    2. Then, build the user message with `format_chat_prompt(intent, instruction)`.
    3. Then, append {"messages": [{"role": "user", "content": <that prompt>},
       {"role": "assistant", "content": <the response>}]}.
    4. Finally, log how many examples you built and return the list.

    This is the conversational format SFTTrainer understands: `finetune_qwen` turns each
    "messages" list into text with the tokenizer's chat template, the same template
    `generate_reply` uses at inference time. The user turn is the prompt, the assistant
    turn is what the model learns to write.

    Example:
    >>> ex = prepare_training_data(train_df)[0]
    >>> [m["role"] for m in ex["messages"]]
    ['user', 'assistant']
    >>> ex["messages"][0]["content"].startswith("You are a helpful customer support agent")
    True
    """
    # TODO (Part D): one chat conversation per training row.
    # 1. for _, row in train_df.iterrows(): skip if pd.isna(row["response"]) or
    #    len(str(row["response"]).strip()) < 10
    # 2. user_msg = format_chat_prompt(row["intent"], row["instruction"])
    # 3. examples.append({"messages": [{"role": "user", "content": user_msg},
    #                                  {"role": "assistant", "content": row["response"]}]})
    # 4. log.info the count and return examples.
    # Take into account that:
    #   - Use format_chat_prompt, don't write a new prompt. The router generates with
    #     the prompt in reply_base_model.py; a model trained on a different prompt
    #     sees text at inference that it never saw in training.
    #   - The roles are exactly "user" and "assistant": the chat template ignores others.
    examples = []
    for _, row in train_df.iterrows():
        if pd.isna(row["response"]) or len(str(row["response"]).strip()) < 10:
            continue
        user_msg = format_chat_prompt(row["intent"], row["instruction"])
        examples.append(
            {
                "messages": [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": row["response"]},
                ]
            }
        )
    log.info(f"Prepared {len(examples)} training examples from {len(train_df)} rows")
    return examples


# LoRA fine-tuning
def finetune_qwen(training_data, output_dir, base_model=None, tokenizer=None):
    """
    LoRA fine-tune Qwen2.5-0.5B-Instruct.

    If base_model and tokenizer are provided, reuses them instead of loading
    from scratch (avoids downloading the model twice).

    Args:
    - training_data: the list from `prepare_training_data`.
    - output_dir: where to save the adapter (the notebook passes
      MODELS_DIR / "qwen_lora", which is where the router loads it from).
    - base_model, tokenizer: an already loaded Qwen and its tokenizer, or None to load them.

    Returns:
        (model, tokenizer, train_time): the PEFT model with the trained adapter, the
        tokenizer and the training time in seconds.

    Steps:
    1. First, load the tokenizer (setting pad_token to eos_token if it has none) and
       the base model in float16 with device_map="auto", unless they were passed in.
       Then set base_model.config.use_cache = False: the cache is for generation only.
    2. Then, the LoRA config: rank LORA_R, alpha LORA_ALPHA, dropout 0.05, adapters on the
       attention projections "q_proj" and "v_proj", no bias, task type CAUSAL_LM. Wrap the
       model with get_peft_model and print its trainable parameters.
    3. Then, build a Dataset from the list, and a formatting_func that turns one
       example's "messages" into text with tokenizer.apply_chat_template(...,
       tokenize=False, add_generation_prompt=False).
    4. Then, the SFTConfig with the constants at the top of the file (epochs, batch size,
       gradient accumulation, learning rate, MAX_SEQ_LENGTH as max_length), fp16, saving
       every epoch, seed RANDOM_SEED and report_to="none".
    5. Then, build the SFTTrainer with the model, the config, the dataset,
       processing_class=tokenizer and the formatting_func, and train it, timed.
    6. Finally, save the model and the tokenizer to output_dir, log it and return.

    LoRA freezes the 0.5B base weights and trains two small matrices of rank r next to
    each projection it targets. print_trainable_parameters should show well under 1% of
    the parameters as trainable: if it shows 100%, the adapter was not applied.
    model.save_pretrained on a PEFT model writes only the adapter (a few MB), which is
    why the router loads the base Qwen first and the adapter on top.

    Example:
    >>> model, tok, secs = finetune_qwen(prepare_training_data(train_df), str(MODELS_DIR / "qwen_lora"))
    trainable params: ... || all params: ... || trainable%: ...
    >>> (MODELS_DIR / "qwen_lora" / "adapter_model.safetensors").exists()
    True
    """
    # TODO (Part D): LoRA fine-tuning with PEFT and TRL's SFTTrainer.
    # 1. AutoTokenizer / AutoModelForCausalLM.from_pretrained(BASE_MODEL, ...) if None;
    #    base_model.config.use_cache = False
    # 2. LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05,
    #    target_modules=["q_proj", "v_proj"], bias="none", task_type=TaskType.CAUSAL_LM)
    #    model = get_peft_model(base_model, lora_config); model.print_trainable_parameters()
    # 3. dataset = Dataset.from_list(training_data); def formatting_func(example): ...
    # 4. SFTConfig(output_dir=..., num_train_epochs=NUM_EPOCHS,
    #    per_device_train_batch_size=BATCH_SIZE,
    #    gradient_accumulation_steps=GRADIENT_ACCUMULATION, learning_rate=LEARNING_RATE,
    #    fp16=True, logging_steps=25, save_strategy="epoch", save_total_limit=2,
    #    seed=RANDOM_SEED, max_length=MAX_SEQ_LENGTH, report_to="none")
    # 5. SFTTrainer(model=model, args=sft_config, train_dataset=dataset,
    #    processing_class=tokenizer, formatting_func=formatting_func); trainer.train()
    # 6. model.save_pretrained(output_dir); tokenizer.save_pretrained(output_dir)
    # Take into account that:
    #   - add_generation_prompt=False in training: the assistant reply is already in the
    #     messages. True is for inference, where the model has to write it.
    #   - Save the tokenizer next to the adapter: the router loads both from output_dir.
    #   - The effective batch size is BATCH_SIZE * GRADIENT_ACCUMULATION.
    output_dir = str(output_dir)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if base_model is None:
        base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.float16, device_map="auto"
        )
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    dataset = Dataset.from_list(training_data)

    def formatting_func(example):
        return tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        fp16=torch.cuda.is_available(),
        bf16=False,  # the T4 has no native bf16, and it can't be combined with fp16
        logging_steps=25,
        save_strategy="epoch",
        save_total_limit=2,
        seed=RANDOM_SEED,
        max_length=MAX_SEQ_LENGTH,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        formatting_func=formatting_func,
    )

    start = time.time()
    trainer.train()
    train_time = time.time() - start

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    log.info(f"Fine-tuned Qwen in {train_time:.0f}s, saved to {output_dir}")
    return model, tokenizer, train_time
