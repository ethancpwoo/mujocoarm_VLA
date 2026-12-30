"""An image-and-instruction action head for the frozen OpenVLA-7B backbone."""
import numpy as np

PATCH_DIM = 16 * 16 * 16


def encode(policy, images, command, cached=None):
    """One 16x16 grid of compressed contextual features and the prompt-end state."""
    import torch
    from PIL import Image
    from src.agent.openvla import DEVICE

    processor, model = policy
    prompt = f"In: What action should the robot take to {command}?\nOut:"
    with torch.inference_mode():
        if cached is None:
            inputs = processor([prompt] * len(images), [Image.fromarray(im) for im in images])
            inputs = inputs.to(DEVICE, dtype=torch.bfloat16)
            ids = inputs.input_ids
            visual = model.vision_backbone(inputs.pixel_values)
        else:
            visual = torch.from_numpy(cached).view(torch.bfloat16).to(DEVICE)
            ids = processor.tokenizer([prompt] * len(cached), return_tensors="pt").input_ids.to(DEVICE)
        if ids[0, -1] != 29871:
            ids = torch.cat([ids, ids.new_full((len(ids), 1), 29871)], 1)
        words = model.get_input_embeddings()(ids)
        patches = model.projector(visual)
        tokens = torch.cat([words[:, :1], patches, words[:, 1:]], dim=1)
        hidden = model.language_model.model(inputs_embeds=tokens, use_cache=False).last_hidden_state
        # Fixed random projection avoids storing 1M floats per image.
        generator = torch.Generator(device='cpu').manual_seed(1729)
        proj = torch.randn(hidden.size(-1), 16, generator=generator).to(DEVICE)
        grid = (hidden[:, 1:257].float() @ proj).flatten(1)
        return torch.cat([grid, hidden[:, -1].float()], 1).cpu().numpy()


def distances(x, y):
    return np.maximum((x*x).sum(1)[:, None] + (y*y).sum(1) - 2 * (x @ y.T), 0.)


def fit(x, actions, width, ridge, prompt_weight):
    # Predict a trajectory aligned at the first gripper closure. Pad short
    # approaches on the left and repeat the last lifting action on the right.
    targets = []
    for a in actions:
        close = int(np.flatnonzero(a[:, 6] == 0)[0])
        targets.append(np.r_[close, a[np.clip(np.arange(-16, 16)+close, 0, len(a)-1)].ravel()])
    targets = np.asarray(targets)
    mean = x.mean(0)
    centered = x - mean
    scale = np.ones_like(mean)
    for region, weight in [(slice(None, PATCH_DIM), 1-prompt_weight),
                           (slice(PATCH_DIM, None), prompt_weight)]:
        scale[region] = np.sqrt(weight / np.maximum((centered[:, region]**2).sum(1).mean(), 1e-8))
    train = centered * scale
    kernel = np.exp(-distances(train, train) / width)
    # Unpenalized constant term preserves sensible marginal predictions.
    coef = np.linalg.solve(kernel + np.eye(len(x))*ridge, np.column_stack([targets, np.ones(len(x))]))
    bias = coef[:, :-1].sum(0) / coef[:, -1].sum()
    alpha = coef[:, :-1] - coef[:, -1:] * bias
    return dict(mean=mean, scale=scale, train=train, width=width, alpha=alpha, bias=bias)


def chunks(head, x):
    z = (x - head['mean']) * head['scale']
    kernel = np.exp(-distances(z, head['train']) / head['width'])
    y = kernel @ head['alpha'] + head['bias']
    result = []
    for row in y:
        close = np.clip(round(row[0]), 1, 16)
        a = row[1:].reshape(32, 7)[16-close:].copy()
        a[:, 6] = np.arange(len(a)) < close
        a[:, :3] = np.clip(a[:, :3], -.025, .025)
        a[:, 3:6] = np.clip(a[:, 3:6], -.10, .10)
        result.append(a)
    return result


def cache_vision(root, count, batch, episode):
    """Encode once on the GPU before loading the much larger language model."""
    from time import monotonic
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from safetensors import safe_open
    from src.agent.openvla import build_model, checkpoint_path, DEVICE

    dest = root / "patches"
    dest.mkdir(exist_ok=True)
    todo = [i for i in range(count) if not (dest/f"{i:04d}.npy").exists()]
    if not todo:
        return
    path = checkpoint_path(None)
    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    vision = build_model(path).vision_backbone
    with safe_open(path/"model-00001-of-00003.safetensors", framework="pt") as f:
        vision.load_state_dict({k.removeprefix("vision_backbone."):f.get_tensor(k)
                                for k in f.keys() if k.startswith("vision_backbone.")}, assign=True)
    vision.to(DEVICE).eval()
    start = monotonic()
    with torch.inference_mode():
        for k in range(0,len(todo),batch):
            group = todo[k:k+batch]
            images = []
            for i in group:
                with episode(i) as ep:
                    images.append(Image.fromarray(ep["rgb"][0]))
            pixels = processor.image_processor(images,return_tensors="pt").pixel_values
            features = vision(pixels.to(DEVICE, dtype=torch.bfloat16)).cpu().view(torch.int16)
            for i, patch in zip(group, features):
                path = dest/f"{i:04d}.npy"
                with path.with_suffix(".tmp").open("wb") as f:
                    np.save(f,patch.numpy())
                path.with_suffix(".tmp").replace(path)
            if k % (batch*5)==0 or k+batch >= len(todo):
                print(f"{k+len(group)}/{len(todo)} patch grids in {monotonic()-start:.1f}s", flush=True)
