# Keys abliteration add-on (k1p5)

Overlay (gated, automatic approval):

**https://huggingface.co/drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on**

Same Keys recipe as k1.0: L10–70 `self_attn.o_proj`, λ=3.5, 7168-d. k1p5 **experts** (`pmul1x-f16`) stay this recipe's stock — do not graft k1.0 `q7x` expert files.

```bash
hf download drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on --local-dir ~/kimi-k31-wo-ablit

# if dense has self_attn.o_proj.q8 (7168, 12288):
python3 ~/kimi-k31-wo-ablit/apply_o_proj.py \
  --src ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --dst ~/models/Kimi-K3.1-Pro-exlr8-k1p5-ablit \
  --sidecar ~/kimi-k31-wo-ablit/o_proj_l10_70_k10.safetensors

# otherwise project on this pack:
python3 ~/kimi-k31-wo-ablit/project_o_proj.py \
  --src ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --dst ~/models/Kimi-K3.1-Pro-exlr8-k1p5-ablit
```

Then serve with this repo's TP=2 launchers, `MODEL=` pointing at the dest. Never write stock in place.
