# starting fresh (Sept 25, 2025)
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, pipeline, set_seed

model_hf = GPT2LMHeadModel.from_pretrained("gpt2")  # 124M parameter model
sd_hf = model_hf.state_dict()

# examine the state dict (the model's parameters)
# for k, v in sd_hf.items():
#     print(k, v.shape)
#
# transformer.wte.weight torch.Size([50257, 768])
# transformer.wpe.weight torch.Size([1024, 768])
# transformer.h.0.ln_1.weight torch.Size([768])
# transformer.h.0.ln_1.bias torch.Size([768])
# ...

# -----------------------------------------------------------------------------
# position embeddings:

# print(
#     sd_hf["transformer.wpe.weight"].view(-1)[:20]
# )  # first 20 position embedding weights
#
# tensor([-0.0188, -0.1974,  0.0040,  0.0113,  0.0638, -0.1050,  0.0369, -0.1680,
#         -0.0491, -0.0565, -0.0025,  0.0135, -0.0042,  0.0151,  0.0166, -0.1381,
#         -0.0063, -0.0461,  0.0267, -0.2042])

# plot the position embeddings:
# the position embeddings have a visible structure
# plt.imshow(sd_hf["transformer.wpe.weight"], cmap="gray")

# individual position embedding channels:
# plt.plot(sd_hf["transformer.wpe.weight"][:, 150], c="red")  # all positions, channel 150
# plt.plot(sd_hf["transformer.wpe.weight"][:, 200], c="green")
# plt.plot(sd_hf["transformer.wpe.weight"][:, 250], c="blue")
# the channels learn sinusoid-like patterns

# -----------------------------------------------------------------------------
# transformer weights:

# plt.imshow(sd_hf["transformer.h.1.attn.c_attn.weight"][:300, :300], cmap="gray")
# all I can really see here is that there is come kind of structure

# plt.show()


# -----------------------------------------------------------------------------
# sample from the pipeline

# note: the example code in the video uses `max_length` instead of `max_new_tokens`;
# it also doesn't set `truncation=True`
generator = pipeline("text-generation", model="gpt2")
set_seed(42)
samples = generator(
    "Hello, I'm a language model,",
    max_new_tokens=60,
    num_return_sequences=5,
    truncation=True,
)
for sample in samples:
    print(sample)
