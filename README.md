# LFM2-1.2B-RAG Arabic Fine-tuning

Fine-tuning [LiquidAI's LFM2-1.2B-RAG](https://huggingface.co/LiquidAI/LFM2-1.2B-RAG) model for Arabic question answering using parameter-efficient techniques. This project explores both LoRA and AdaLoRA approaches on the Arabic Reading Comprehension Dataset (ARCD).

## Overview

This repository contains the complete pipeline for fine-tuning LFM2-1.2B-RAG on Arabic QA tasks, including data preparation, training scripts, evaluation metrics, and model comparison. The models are optimized for extractive question answering from Arabic text with context.

**Live Demo:** Try the AdaLoRA fine-tuned model at [https://huggingface.co/spaces/azeddinShr/LFM2-1.2B-RAG-ARABIC-Demo](https://huggingface.co/spaces/azeddinShr/LFM2-1.2B-RAG-ARABIC-Demo)

## Key Features

- Parameter-efficient fine-tuning using LoRA and AdaLoRA
- Comprehensive evaluation with standard QA metrics (EM, F1, ROUGE-L)
- RAGAS evaluation for RAG-specific metrics (faithfulness, relevancy, correctness)
- Comparative analysis between different adaptation methods
- Ready-to-use inference code

## Models

Two fine-tuned versions are available:

| Model | Method | Parameters | HuggingFace |
|-------|--------|------------|-------------|
| LFM2-1.2B-RAG-ARABIC-LoRA | LoRA | ~11M trainable | [azeddinShr/LFM2-1.2B-RAG-ARABIC-LoRA](https://huggingface.co/azeddinShr/LFM2-1.2B-RAG-ARABIC-LoRA) |
| LFM2-1.2B-RAG-ARABIC-AdaLoRA | AdaLoRA | ~8M trainable | [azeddinShr/LFM2-1.2B-RAG-ARABIC-AdaLoRA](https://huggingface.co/azeddinShr/LFM2-1.2B-RAG-ARABIC-AdaLoRA) |

## Performance Highlights

The AdaLoRA model achieves **5.39/10** on the Arabic Broad Benchmark (ABB) RAG QA category, performing competitively with significantly larger models:

- Comparable to GPT-4.1-nano (5.41) and Granite-3.3-8B (5.49)
- Outperforms Llama-3.1-8B (5.02) and Phi-4-mini (4.93)
- Only **1.2B parameters** - ideal for edge deployment

For detailed benchmark results, see the [AdaLoRA model card](https://huggingface.co/azeddinShr/LFM2-1.2B-RAG-ARABIC-AdaLoRA).

## Quick Start

### Installation

```bash
pip install transformers accelerate datasets evaluate rouge-score ragas langchain-openai bitsandbytes trl peft
```

### Inference

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "azeddinShr/LFM2-1.2B-RAG-ARABIC-AdaLoRA"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

context = "نيوم هو مشروع ضخم في شمال غرب السعودية بتكلفة 500 مليار دولار."
question = "ما هي تكلفة مشروع نيوم؟"

prompt = f"استخدم السياق التالي للإجابة على السؤال:\n\n{context}\n\nالسؤال: {question}"

messages = [{"role": "user", "content": prompt}]
input_ids = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)

with torch.no_grad():
    outputs = model.generate(
        input_ids,
        max_new_tokens=150,
        temperature=0.0,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

answer = tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True)
print(answer)  # Output: 500 مليار دولار
```

### Training

To reproduce the fine-tuning:

```bash
# Open and run the notebook
jupyter notebook LFM2_1_2B_RAG_FT.ipynb
```

The notebook includes:
1. Data preparation and formatting
2. Baseline model evaluation
3. LoRA fine-tuning
4. AdaLoRA fine-tuning
5. Comprehensive evaluation and comparison

## Dataset

**ARCD (Arabic Reading Comprehension Dataset)**
- Source: [hsseinmz/arcd](https://huggingface.co/datasets/hsseinmz/arcd)
- Language: Modern Standard Arabic
- Task: Extractive question answering
- Splits:
  - Training: 693 examples
  - Validation: 351 examples
  - Test: 351 examples

## Training Configuration

### LoRA
- Rank: 16
- Alpha: 32
- Dropout: 0.05
- Target modules: GLU, Multi-Head Attention, Convolution layers
- Trainable parameters: ~11M (0.94%)

### AdaLoRA
- Initial rank: 16
- Target rank: 8
- Initial adapter rank: 12
- Dynamic rank allocation based on importance
- Trainable parameters: ~8M (0.71%)

### Common Hyperparameters
- Epochs: 10
- Batch size: 16 (effective)
- Learning rate: 2e-4
- Scheduler: Cosine with warmup
- Precision: bfloat16
- Optimizer: AdamW

## Evaluation Metrics

Models are evaluated using:

1. **Standard QA Metrics**
   - Exact Match (EM)
   - F1 Score
   - ROUGE-L

2. **RAGAS Metrics** (RAG-specific)
   - Faithfulness: Answer consistency with context
   - Answer Relevancy: Question-answer relevance
   - Answer Correctness: Semantic and factual accuracy

## Project Structure

```
lfm2/
├── LFM2_1_2B_RAG_FT.ipynb      # Main training and evaluation notebook
├── README.md                    # This file
├── train.json                   # Formatted training data
├── val.json                     # Formatted validation data
├── test.json                    # Formatted test data
└── baseline_predictions.json   # Baseline model outputs
```

## Use Cases

- Arabic question answering systems
- RAG applications for Arabic content
- Information extraction from Arabic documents
- Educational tools for Arabic comprehension
- Chatbots with grounded Arabic responses

## Limitations

- Optimized for extractive QA; not suitable for open-ended generation
- Trained on Modern Standard Arabic; dialectal Arabic may have reduced performance
- Requires context to generate accurate answers
- May reflect biases present in training data

## Citation

If you use this work, please cite:

```bibtex
@misc{lfm2-arabic-qa-2025,
  author = {Azeddin Sahir},
  title = {LFM2-1.2B-RAG Arabic Fine-tuning with LoRA and AdaLoRA},
  year = {2025},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/yourusername/lfm2-arabic-qa}}
}
```

## Acknowledgments

- **LiquidAI** for the LFM2-1.2B-RAG base model
- **ARCD Dataset** contributors
- **Hugging Face** ecosystem (Transformers, PEFT, TRL)
- **AdaLoRA** methodology by Zhang et al.

## License

This project follows the licensing terms of the base model (LFM1.0). See [LICENSE](LICENSE) for details.

## Contact

- **Author:** Azeddin Sahir
- **Email:** azdinsahir11@gmail.com
- **HuggingFace:** [azeddinShr](https://huggingface.co/azeddinShr)
- **Demo:** [LFM2 Arabic QA Demo](https://huggingface.co/spaces/azeddinShr/LFM2-1.2B-RAG-ARABIC-Demo)

For questions, issues, or collaboration opportunities, please open an issue or reach out directly.

---

**Note:** This is a research project. Always validate model outputs for your specific use case and domain.
