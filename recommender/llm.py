# -*- coding: utf-8 -*-
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_llama_model(model_path="/root/autodl-tmp/models/llamaTest"):
    """Load LLaMA model in 4-bit quantization with CPU offloading."""
    print("[LLM] Loading LLaMA-3-8B-Instruct in 4-bit with CPU offload...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Quantization configuration for memory efficiency
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    # Automatically map model layers to available devices
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        quantization_config=bnb_config
    )

    return tokenizer, model


def explain_recommendation_llama(user_id, user_history_texts, rec_items_info, tokenizer, model):
    """Generate natural language explanations for recommendations using LLaMA."""
    # Format recommended products into a numbered list
    product_list_text = "\n".join([f"{i+1}. {item['title']}" for i, item in enumerate(rec_items_info)])

    # Prompt template: user history + recommended products
    prompt = f"""
You are a personalized recommendation explanation assistant.
User review history:
{user_history_texts}

Recommended products:
{product_list_text}

For each product, write one short sentence (max 20 words) explaining why it matches the user's preferences. 
Avoid repeating the same reason for multiple products. 
Output only the numbered list of reasons, no extra text.
"""

    # Encode input for the model
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    # Generate explanations with controlled randomness
    outputs = model.generate(
        **inputs,
        max_new_tokens=500,
        do_sample=True,
        temperature=0.7
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)
