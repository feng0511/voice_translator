# translation_engine

Local Transformer English-to-Chinese translation package used by `voice_translate`.

## Structure

- `src/translation_engine`: package code
- `assets/data`: training/validation TSV
- `assets/checkpoints`: model checkpoints

## Install (editable)

```bash
pip install -e .
```

## Common Commands

```bash
python -m translation_engine.train_transformer
python -m translation_engine.transformer_api
python -m translation_engine.translate --checkpoint assets/checkpoints/best.pt --text "Hello world"
```
