# Export fine-tuned model to Ollama

After `python training/finetune_unsloth.py`:

1. **Merge LoRA (optional)** — use Unsloth `save_pretrained_merged` or Hugging Face merge script into a full folder.
2. **Convert to GGUF** — use `llama.cpp` `convert_hf_to_gguf.py` or Ollama’s import from Safetensors if supported for your base model.
3. **Create Ollama model** — in the project root, create `Modelfile.legal`:

```dockerfile
FROM ./path/to/your-merged-model-or-gguf
PARAMETER temperature 0.2
SYSTEM You answer legal questions using only provided context. Refuse when context is insufficient.
```

```bash
ollama create legal-assistant-lora -f Modelfile.legal
```

4. **Configure app** — in `.env`:

```env
LLM_PROVIDER=ollama
OLLAMA_CHAT_MODEL=legal-assistant-lora
```

5. **Run app** — `streamlit run main.py`

Embeddings stay separate (`EMBEDDING_MODEL`); only the chat model swaps to your fine-tune.