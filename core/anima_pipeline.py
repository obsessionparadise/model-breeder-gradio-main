"""A small text-to-image pipeline for Anima (added in v3.1).

diffusers 0.43 only offers Anima as "modular" blocks that expect a Hugging Face repo. This is the same sequence of steps
(diffusers/modular_pipelines/anima) as one ordinary pipeline, so it takes models already loaded from local files and works
with the app's offload modes, live progress and cancel button.
"""
import numpy as np
import torch
from diffusers import DiffusionPipeline
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor


class AnimaLocalPipeline(DiffusionPipeline):
    model_cpu_offload_seq = 'text_encoder->text_conditioner->transformer->vae'

    def __init__(self, scheduler, vae, text_encoder, tokenizer, t5_tokenizer, text_conditioner, transformer):
        super().__init__()
        self.register_modules(scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                              t5_tokenizer=t5_tokenizer, text_conditioner=text_conditioner, transformer=transformer)
        self.vae_scale_factor = 2 ** len(vae.temperal_downsample)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)

    def _encode(self, prompt: str, device, dtype):
        """Qwen3 reads the prompt; the adapter turns that plus the T5 token ids into what the transformer expects."""
        q = self.tokenizer([prompt], padding='longest', max_length=512, truncation=True, return_tensors='pt')
        ids, mask = q.input_ids.long(), q.attention_mask.long()
        if ids.shape[-1] == 0:                               # an empty negative prompt has no Qwen tokens at all
            ids, mask = torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1), dtype=torch.long)
        ids, mask = ids.to(device), mask.to(device)
        hidden = self.text_encoder(input_ids=ids, attention_mask=mask).last_hidden_state.to(dtype)
        hidden = hidden * mask.unsqueeze(-1).to(hidden)
        t = self.t5_tokenizer([prompt], padding='longest', max_length=512, truncation=True, return_tensors='pt')
        return self.text_conditioner(source_hidden_states=hidden, target_input_ids=t.input_ids.to(device),
                                     target_attention_mask=t.attention_mask.to(device),
                                     source_attention_mask=mask).to(dtype)

    @torch.no_grad()
    def __call__(self, prompt, negative_prompt='', num_inference_steps=40, guidance_scale=5.0, width=1024,
                 height=1024, num_images_per_prompt=1, generator=None, callback_on_step_end=None,
                 callback_on_step_end_tensor_inputs=None):
        device = self._execution_device
        dtype = self.transformer.dtype
        use_cfg = guidance_scale > 1.0
        cond = self._encode(prompt, device, dtype)
        uncond = self._encode(negative_prompt or '', device, dtype) if use_cfg else None

        factor = self.vae_scale_factor
        shape = (num_images_per_prompt, self.transformer.config.out_channels, 1, height // factor, width // factor)
        latents = randn_tensor(shape, generator=generator, device=device, dtype=torch.float32)
        padding = latents.new_zeros(shape[0], 1, *shape[2:], dtype=dtype)     # no padding: a channel of zeros
        self.scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / num_inference_steps, num_inference_steps),
                                     device=device)
        self.scheduler.set_begin_index(0)

        for step, t in enumerate(self.scheduler.timesteps):
            sigma = (t / self.scheduler.config.num_train_timesteps).expand(latents.shape[0]).to(dtype)

            def predict(context):
                return self.transformer(hidden_states=torch.cat([latents.to(dtype), padding], dim=1), timestep=sigma,
                                        encoder_hidden_states=context.expand(latents.shape[0], -1, -1),
                                        return_dict=False)[0]

            noise = predict(cond)
            if use_cfg:
                negative = predict(uncond)
                noise = negative + guidance_scale * (noise - negative)
            latents = self.scheduler.step(noise.float(), t, latents, return_dict=False)[0]
            if callback_on_step_end is not None:
                callback_on_step_end(self, step, t, {'latents': latents[:, :, 0]})

        vae = self.vae
        z = vae.config.z_dim
        x = latents.to(vae.dtype)
        mean = torch.tensor(vae.config.latents_mean, device=x.device, dtype=x.dtype).view(1, z, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=x.device, dtype=x.dtype).view(1, z, 1, 1, 1)
        image = vae.decode(x * std + mean, return_dict=False)[0][:, :, 0]
        image = self.image_processor.postprocess(image.float(), output_type='pil')
        self.maybe_free_model_hooks()
        return ImagePipelineOutput(images=image)
